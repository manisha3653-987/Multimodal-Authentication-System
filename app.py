import os, glob, pickle, warnings, base64, io, tempfile, subprocess
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='static', template_folder='templates')

# ── CORS: allow all origins, all methods, all headers ─────────────────────────
CORS(app, resources={r"/*": {"origins": "*"}},
     allow_headers=["Content-Type", "Authorization"],
     methods=["GET", "POST", "OPTIONS"])

# Increase max payload size to 50MB (base64 audio+image can be large)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
VOICE_DB_DIR  = os.path.join(BASE_DIR, 'voice_database')
GMM_MODEL_DIR = os.path.join(BASE_DIR, 'gmm_models')
FACE_IMG_DIR  = os.path.join(BASE_DIR, 'captured_images')

for d in [VOICE_DB_DIR, GMM_MODEL_DIR, FACE_IMG_DIR]:
    os.makedirs(d, exist_ok=True)

VOICE_REJECT_THRESHOLD = -60
FACE_REJECT_THRESHOLD  = 0.55
FUSION_THRESHOLD       = 0.45
VOICE_WEIGHT           = 0.5
FACE_WEIGHT            = 0.5

try:
    import face_recognition
    FACE_AVAILABLE = True
    print("[OK] face_recognition loaded")
except ImportError as e:
    FACE_AVAILABLE = False
    print(f"[WARN] face_recognition not available: {e}")

try:
    import python_speech_features as mfcc
    from scipy.io.wavfile import read as wav_read
    from sklearn.mixture import GaussianMixture
    VOICE_AVAILABLE = True
    print("[OK] voice libraries loaded")
except ImportError as e:
    VOICE_AVAILABLE = False
    print(f"[WARN] voice libraries not available: {e}")

try:
    import cv2
    CV2_AVAILABLE = True
    print("[OK] cv2 loaded")
except ImportError:
    CV2_AVAILABLE = False
    print("[WARN] cv2 not available")

# ── Add CORS headers to every response including errors ───────────────────────
@app.after_request
def add_cors(response):
    response.headers['Access-Control-Allow-Origin']  = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

@app.errorhandler(413)
def request_too_large(e):
    return jsonify({'success': False, 'error': 'Payload too large — audio or image is too big'}), 413

# ── Audio conversion: WebM/Ogg → WAV ─────────────────────────────────────────
def convert_to_wav(raw_bytes):
    # Try 1: pydub
    try:
        from pydub import AudioSegment
        seg     = AudioSegment.from_file(io.BytesIO(raw_bytes))
        seg     = seg.set_channels(1).set_sample_width(2)
        sr      = seg.frame_rate
        samples = np.array(seg.get_array_of_samples(), dtype=np.int16)
        print(f"[audio] pydub OK — sr={sr}, samples={len(samples)}")
        return sr, samples
    except Exception as e1:
        print(f"[audio] pydub failed: {e1}")

    # Try 2: ffmpeg CLI
    src_path = dst_path = None
    try:
        src_fd, src_path = tempfile.mkstemp(suffix='.webm')
        dst_fd, dst_path = tempfile.mkstemp(suffix='.wav')
        os.close(src_fd); os.close(dst_fd)
        with open(src_path, 'wb') as f:
            f.write(raw_bytes)
        result = subprocess.run(
            ['ffmpeg', '-y', '-i', src_path,
             '-ar', '16000', '-ac', '1', '-sample_fmt', 's16', dst_path],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-300:])
        from scipy.io.wavfile import read as _wav_read
        sr, audio = _wav_read(dst_path)
        print(f"[audio] ffmpeg CLI OK — sr={sr}")
        return sr, audio
    except Exception as e2:
        print(f"[audio] ffmpeg CLI failed: {e2}")
    finally:
        for p in [src_path, dst_path]:
            try:
                if p and os.path.exists(p): os.unlink(p)
            except: pass

    # Try 3: scipy direct (already a real WAV)
    from scipy.io.wavfile import read as _wav_read
    sr, audio = _wav_read(io.BytesIO(raw_bytes))
    print(f"[audio] scipy direct OK — sr={sr}")
    return sr, audio

def extract_voice_features(audio, sr):
    feat = mfcc.mfcc(audio, samplerate=sr, winlen=0.025, winstep=0.01,
                     numcep=24, nfft=2048)
    feat = (feat - np.mean(feat, axis=0)) / (np.std(feat, axis=0) + 1e-8)
    return feat

def minmax_norm(value, vmin, vmax):
    return 0.5 if vmax == vmin else (value - vmin) / (vmax - vmin)

def load_gmm_models():
    files    = sorted(glob.glob(os.path.join(GMM_MODEL_DIR, '*.pkl')))
    models   = [pickle.load(open(f, 'rb')) for f in files]
    speakers = [os.path.splitext(os.path.basename(f))[0] for f in files]
    return models, speakers

def load_face_database():
    encodings, names = [], []
    if not FACE_AVAILABLE:
        return encodings, names
    for person in os.listdir(FACE_IMG_DIR):
        pdir = os.path.join(FACE_IMG_DIR, person)
        if not os.path.isdir(pdir): continue
        imgs = [f for f in os.listdir(pdir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        if not imgs: continue
        img = face_recognition.load_image_file(os.path.join(pdir, imgs[0]))
        enc = face_recognition.face_encodings(img)
        if enc:
            encodings.append(enc[0]); names.append(person)
    return encodings, names

def compute_fusion_result(voice_identity, raw_voice_ll, face_identity, raw_face_dist, voice_score_map):
    # Cast to plain Python bool — numpy bools are NOT JSON serializable
    voice_unknown  = bool(raw_voice_ll < VOICE_REJECT_THRESHOLD)
    face_unknown   = bool(raw_face_dist > FACE_REJECT_THRESHOLD)
    voice_norm     = float(np.clip(minmax_norm(raw_voice_ll, VOICE_REJECT_THRESHOLD, VOICE_REJECT_THRESHOLD + 60), 0, 1))
    face_norm      = float(np.clip(1.0 - raw_face_dist, 0, 1))
    fused_score    = float(VOICE_WEIGHT * voice_norm + FACE_WEIGHT * face_norm)
    identity_match = bool(voice_identity == face_identity)

    if voice_unknown and face_unknown:
        reason = 'Both voice and face are unrecognised'; accepted = False
    elif voice_unknown:
        reason = f'Voice not recognised (face matched: {face_identity})'; accepted = False
    elif face_unknown:
        reason = f'Face not recognised (voice matched: {voice_identity})'; accepted = False
    elif not identity_match:
        reason = f'Identity mismatch — voice: {voice_identity}, face: {face_identity}'; accepted = False
    elif fused_score < FUSION_THRESHOLD:
        reason = f'Fused score {fused_score:.3f} below threshold {FUSION_THRESHOLD}'; accepted = False
    else:
        reason = f'Welcome, {face_identity}!'; accepted = True

    return dict(
        accepted       = bool(accepted),
        fused_score    = round(fused_score, 3),
        voice_norm     = round(voice_norm, 3),
        face_norm      = round(face_norm, 3),
        voice_unknown  = voice_unknown,
        face_unknown   = face_unknown,
        identity_match = identity_match,
        reason         = reason,
        identity       = face_identity if accepted else None
    )

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/dashboard')
def dashboard():
    return send_from_directory('templates', 'dashboard.html')

@app.route('/api/ping')
def ping():
    return jsonify({'status': 'ok'})

@app.route('/api/status')
def status():
    models, speakers = load_gmm_models()
    face_enc, face_names = load_face_database()
    enrolled = list(set(speakers) & set(face_names))
    return jsonify({'voice_available': VOICE_AVAILABLE, 'face_available': FACE_AVAILABLE,
                    'enrolled_users': enrolled, 'voice_speakers': speakers, 'face_names': face_names})

@app.route('/api/enroll/voice', methods=['POST', 'OPTIONS'])
def enroll_voice():
    if request.method == 'OPTIONS':
        return '', 204
    if not VOICE_AVAILABLE:
        return jsonify({'success': False, 'error': 'Voice libraries not installed'}), 400
    data = request.json
    name = data.get('name', '').strip()
    audio_clips = data.get('audio_clips', [])
    if not name or len(audio_clips) < 1:
        return jsonify({'success': False, 'error': 'Name and at least 1 audio clip required'}), 400
    source_dir = os.path.join(VOICE_DB_DIR, name)
    os.makedirs(source_dir, exist_ok=True)
    try:
        features = np.array([])
        for i, clip_b64 in enumerate(audio_clips):
            raw_bytes = base64.b64decode(clip_b64)
            sr, audio = convert_to_wav(raw_bytes)
            from scipy.io.wavfile import write as wav_write
            wav_write(os.path.join(source_dir, f'{i+1}.wav'), sr, audio.astype(np.int16))
            if audio.ndim > 1: audio = audio[:, 0]
            vec      = extract_voice_features(audio.astype(float), sr)
            features = vec if features.size == 0 else np.vstack((features, vec))
        gmm = GaussianMixture(n_components=min(16, max(4, len(features)//10)),
                              max_iter=200, covariance_type='diag', n_init=3)
        gmm.fit(features)
        with open(os.path.join(GMM_MODEL_DIR, f'{name}.pkl'), 'wb') as f:
            pickle.dump(gmm, f)
        return jsonify({'success': True, 'message': f'Voice enrolled for {name}'})
    except Exception as e:
        import traceback
        return jsonify({'success': False, 'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/enroll/face', methods=['POST', 'OPTIONS'])
def enroll_face():
    if request.method == 'OPTIONS':
        return '', 204
    if not FACE_AVAILABLE:
        return jsonify({'success': False, 'error': 'Face libraries not installed'}), 400
    data = request.json
    name = data.get('name', '').strip()
    image = data.get('image', '')
    if not name or not image:
        return jsonify({'success': False, 'error': 'Name and image required'}), 400
    person_dir = os.path.join(FACE_IMG_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    try:
        img_bytes = base64.b64decode(image.split(',')[-1])
        idx       = len([f for f in os.listdir(person_dir) if f.endswith('.jpg')]) + 1
        img_path  = os.path.join(person_dir, f'{name}_{idx}.jpg')
        with open(img_path, 'wb') as f:
            f.write(img_bytes)
        img = face_recognition.load_image_file(img_path)
        enc = face_recognition.face_encodings(img)
        if not enc:
            os.remove(img_path)
            return jsonify({'success': False, 'error': 'No face detected — ensure good lighting and face the camera directly'}), 400
        return jsonify({'success': True, 'message': f'Face enrolled for {name} (photo {idx})'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/authenticate', methods=['POST', 'OPTIONS'])
def authenticate():
    if request.method == 'OPTIONS':
        return '', 204

    data      = request.json
    audio_b64 = data.get('audio', '')
    image_b64 = data.get('image', '')

    voice_identity = 'unknown'; best_voice_ll = VOICE_REJECT_THRESHOLD - 1; voice_score_map = {}
    if VOICE_AVAILABLE and audio_b64:
        try:
            models, speakers = load_gmm_models()
            if models:
                sr, audio = convert_to_wav(base64.b64decode(audio_b64))
                if audio.ndim > 1: audio = audio[:, 0]
                vector         = extract_voice_features(audio.astype(float), sr)
                raw_lls        = np.array([m.score(vector) for m in models])
                voice_score_map= {spk: ll for spk, ll in zip(speakers, raw_lls)}
                best_idx       = int(np.argmax(raw_lls))
                best_voice_ll  = raw_lls[best_idx]
                voice_identity = speakers[best_idx] if best_voice_ll >= VOICE_REJECT_THRESHOLD else 'unknown'
                print(f"[voice] best={voice_identity} ll={best_voice_ll:.2f}")
        except Exception as e:
            print(f"[voice] error: {e}")

    face_identity = 'unknown'; raw_face_dist = 1.0
    if FACE_AVAILABLE and image_b64:
        try:
            known_enc, known_names = load_face_database()
            if known_enc:
                img_bytes = base64.b64decode(image_b64.split(',')[-1])
                nparr = np.frombuffer(img_bytes, np.uint8)
                if CV2_AVAILABLE:
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    from PIL import Image
                    rgb = np.array(Image.open(io.BytesIO(img_bytes)))
                locs = face_recognition.face_locations(rgb)
                encs = face_recognition.face_encodings(rgb, locs)
                if encs:
                    distances     = face_recognition.face_distance(known_enc, encs[0])
                    best_face_idx = int(np.argmin(distances))
                    raw_face_dist = distances[best_face_idx]
                    face_identity = known_names[best_face_idx] if raw_face_dist <= FACE_REJECT_THRESHOLD else 'unknown'
                    print(f"[face] best={face_identity} dist={raw_face_dist:.3f}")
        except Exception as e:
            print(f"[face] error: {e}")

    result = compute_fusion_result(voice_identity, best_voice_ll, face_identity, raw_face_dist, voice_score_map)
    result.update(
        voice_identity = str(voice_identity),
        face_identity  = str(face_identity),
        voice_ll       = round(float(best_voice_ll), 4),
        face_dist      = round(float(raw_face_dist), 4),
    )
    print(f"[auth] result: accepted={result['accepted']} reason={result['reason']}")
    return jsonify(result)

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  BioAuth backend starting on http://localhost:5000")
    print("="*50 + "\n")
    # host='0.0.0.0' makes it reachable from any interface
    app.run(debug=True, host='0.0.0.0', port=5000)
