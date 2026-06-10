// local-pronunce UI: record audio, POST to /api/practice, render results.
const $ = (s) => document.querySelector(s);

const state = {
  mediaRecorder: null,
  chunks: [],
  stream: null,
  recording: false,
  backends: [],
  info: {},
  preferredMime: null,
};

function setStatus(msg, level = 'ok') {
  const el = $('#status');
  el.innerHTML = `<span class="${level}">${msg}</span>`;
}

function setScoreColor(scoreEl, score) {
  if (score >= 80) scoreEl.style.background = `conic-gradient(var(--good) ${score * 3.6}deg, #0b1220 0deg)`;
  else if (score >= 50) scoreEl.style.background = `conic-gradient(var(--warn) ${score * 3.6}deg, #0b1220 0deg)`;
  else scoreEl.style.background = `conic-gradient(var(--bad) ${score * 3.6}deg, #0b1220 0deg)`;
}

function pickMime() {
  const candidates = [
    'audio/webm;codecs=opus',
    'audio/webm',
    'audio/ogg;codecs=opus',
    'audio/mp4',
  ];
  for (const c of candidates) {
    if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(c)) return c;
  }
  return '';
}

async function loadInfo() {
  try {
    const r = await fetch('/api/backends');
    const data = await r.json();
    state.info = data;
    state.backends = data.backends;
    const sel = $('#backend-select');
    sel.innerHTML = '';
    const recommended = data.recommended_backend;
    for (const b of data.backends) {
      const opt = document.createElement('option');
      const tags = [];
      if (b.available) {
        if (b.name === recommended) tags.push('recomendado');
        if (b.name === 'wav2vec2') tags.push('más preciso');
        if (b.name === 'allosaurus') tags.push('CPU-friendly');
      } else {
        tags.push('no instalado');
      }
      opt.value = b.name;
      opt.textContent = `${b.name}${tags.length ? '  (' + tags.join(', ') + ')' : ''}`;
      if (!b.available) opt.disabled = true;
      sel.appendChild(opt);
    }
    if (recommended && data.backends.find(b => b.name === recommended && b.available)) {
      sel.value = recommended;
    }
    const parts = [];
    parts.push(`espeak-ng: ${data.espeak_available ? 'OK' : 'no disponible'}`);
    parts.push(`CUDA: ${data.cuda_available ? 'sí' : 'no'}`);
    parts.push(`Whisper: ${data.whisper_model}`);
    parts.push(`Backends: ${data.backends.filter(b => b.available).map(b => b.name).join(', ') || 'ninguno'}`);
    if (data.cuda_available) {
      parts.push('💡 wav2vec2 (GPU) suele ser ~2-3x más preciso que Allosaurus para inglés');
    } else {
      parts.push('💡 Sin GPU: usa Allosaurus. Para más precisión, prueba en el portátil con RTX 5060');
    }
    setStatus(parts.join(' · '), data.backends.some(b => b.available) ? 'ok' : 'bad');
  } catch (err) {
    setStatus('error al cargar backends: ' + err.message, 'bad');
  }
}

async function startRecording() {
  if (state.recording) return;
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
  } catch (err) {
    alert('No se pudo acceder al micrófono: ' + err.message);
    return;
  }
  state.chunks = [];
  const mime = pickMime();
  state.preferredMime = mime;
  try {
    state.mediaRecorder = mime ? new MediaRecorder(state.stream, { mimeType: mime }) : new MediaRecorder(state.stream);
  } catch (err) {
    alert('MediaRecorder no soportado: ' + err.message);
    return;
  }
  state.mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size) state.chunks.push(e.data);
  };
  state.mediaRecorder.onstop = async () => {
    const blob = new Blob(state.chunks, { type: state.preferredMime || 'audio/webm' });
    const url = URL.createObjectURL(blob);
    $('#playback').src = url;
    state.lastBlob = blob;
    $('#record-btn').disabled = false;
    $('#record-btn').classList.remove('danger', 'pulse');
    $('#record-btn').textContent = 'Grabar';
    $('#stop-btn').disabled = true;
    state.recording = false;
    if (state.stream) {
      state.stream.getTracks().forEach(t => t.stop());
      state.stream = null;
    }
    await submit(blob);
  };
  state.mediaRecorder.start();
  state.recording = true;
  $('#record-btn').disabled = true;
  $('#record-btn').classList.add('danger', 'pulse');
  $('#record-btn').textContent = '● Grabando...';
  $('#stop-btn').disabled = false;
}

function stopRecording() {
  if (state.mediaRecorder && state.recording) {
    state.mediaRecorder.stop();
  }
}

async function submit(blob) {
  const text = $('#text-input').value.trim();
  if (!text) {
    alert('Escribe la frase o palabra a practicar primero.');
    return;
  }
  const backend = $('#backend-select').value;
  const denoise = $('#denoise').checked;
  const fd = new FormData();
  const filename = blob.type.includes('mp4') ? 'audio.mp4' : (blob.type.includes('ogg') ? 'audio.ogg' : 'audio.webm');
  fd.append('audio', blob, filename);
  fd.append('text', text);
  fd.append('backend', backend);
  fd.append('denoise', denoise ? 'true' : 'false');
  $('#result').classList.remove('hidden');
  $('#score-value').textContent = '...';
  $('#detected-text').textContent = 'procesando...';
  $('#backend-used').textContent = backend;
  $('#audio-info').textContent = '...';
  $('#elapsed').textContent = '...';
  $('#global-notes').innerHTML = '';
  $('#words-table tbody').innerHTML = '';
  $('#ref-ipa').textContent = '...';
  $('#detected-ipa').textContent = '...';
  try {
    const r = await fetch('/api/practice', { method: 'POST', body: fd });
    if (!r.ok) {
      const t = await r.text();
      throw new Error(t);
    }
    const data = await r.json();
    renderResult(data);
  } catch (err) {
    alert('Error al procesar: ' + err.message);
  }
}

function renderResult(data) {
  const score = data.score.score;
  $('#score-value').textContent = score.toFixed(1);
  setScoreColor($('#score-circle'), score);
  $('#detected-text').textContent = data.detected_text || '(no detectado)';
  $('#backend-used').textContent = `${data.backend}${data.backend_error ? ' ⚠️' : ''}`;
  const inDur = data.input_duration_sec ? data.input_duration_sec.toFixed(2) + 's' : '?';
  const outDur = data.duration_sec ? data.duration_sec.toFixed(2) + 's' : '?';
  $('#audio-info').textContent = `entrada ${inDur} → procesado ${outDur}`;
  $('#elapsed').textContent = `${data.elapsed_ms} ms`;
  const notes = (data.score.notes || []).slice();
  if (data.backend_error) notes.push('backend error: ' + data.backend_error);
  $('#global-notes').innerHTML = notes.map(n => `· ${n}`).join('<br>');

  const tbody = $('#words-table tbody');
  tbody.innerHTML = '';
  for (const w of data.score.words) {
    const tr = document.createElement('tr');
    tr.className = w.asr_match ? 'match' : 'miss';
    const cls = w.score >= 80 ? 'good' : (w.score >= 50 ? 'warn' : 'bad');
    tr.innerHTML = `
      <td>${w.word}</td>
      <td><span class="score-pill ${cls}">${w.score.toFixed(1)}</span></td>
      <td><code>${w.expected_ipa || '–'}</code></td>
      <td><code>${w.detected_ipa || '–'}</code></td>
      <td>${(w.notes || []).map(n => `<div>· ${n}</div>`).join('') || '–'}</td>
    `;
    tbody.appendChild(tr);
  }
  $('#ref-ipa').textContent = data.reference_ipa || '–';
  $('#detected-ipa').textContent = data.detected_ipa_phrase || '–';
  if (data.reference_audio_b64) {
    const bytes = Uint8Array.from(atob(data.reference_audio_b64), c => c.charCodeAt(0));
    const blob = new Blob([bytes], { type: 'audio/wav' });
    $('#ref-audio').src = URL.createObjectURL(blob);
  } else {
    $('#ref-audio').removeAttribute('src');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadInfo();
  $('#record-btn').addEventListener('click', startRecording);
  $('#stop-btn').addEventListener('click', stopRecording);
  $('#text-input').value = 'She sells seashells by the seashore';
});
