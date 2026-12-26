const $ = id => document.getElementById(id);
const canvas = $('twin');
const ctx = canvas.getContext('2d');
const uploadForm = $('upload-form');
const uploadInput = $('upload-video');
const uploadButton = $('upload-submit');
const uploadStatus = $('upload-status');
const imageForm = $('image-form');
const imageInput = $('upload-image');
const imageButton = $('image-submit');
const imageStatus = $('image-status');
let items = new Map();
let seenDecisions = new Set();
let lanes = ['review'];
let currentRunId = null;
let uploading = false;
let imageUploading = false;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, c =>
    ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

function update(status) {
  if (currentRunId !== status.run_id) {
    if (currentRunId !== null) {
      $('feed-image').src = '/stream.mjpg?run=' + encodeURIComponent(status.run_id);
    }
    currentRunId = status.run_id;
    items.clear();
    seenDecisions.clear();
    lanes = ['review'];
  }

  $('state').textContent = status.error ? 'Error' :
    status.idle ? 'Ready' : status.finished ? 'Finished' : 'Running';
  $('state').title = status.error || '';
  $('feedmode').textContent = status.idle ? 'Waiting' :
    status.finished ? 'Finished' : 'Processing';
  $('fps').textContent = status.idle ? '—' : status.fps.toFixed(1);
  $('p50').textContent = status.pipeline_p50_ms ?? '—';
  $('p95').textContent = status.pipeline_p95_ms ?? '—';
  $('count').textContent = status.material_policy_enabled ?
    status.decisions_total + ' suggestions, ' + status.pending_tracks + ' pending' :
    status.duplicate_gate_enabled ?
      status.decisions_total + ' suggestions, ' + status.suppressed_duplicate_candidates + ' duplicate candidates held' :
      status.decisions_total + ' suggestions';
  const busy = !status.idle && !status.finished;
  uploadButton.disabled = uploading || imageUploading || busy;
  imageButton.disabled = uploading || imageUploading || busy;

  if (!uploading && status.error) {
    uploadStatus.textContent = 'Processing stopped: ' + status.error;
  } else if (!uploading && status.idle) {
    uploadStatus.textContent = 'Choose an MP4 to run inference on the Jetson.';
  } else if (!uploading && !status.finished) {
    uploadStatus.textContent = 'The Jetson is processing frames. You can upload another video when it finishes.';
  } else if (!uploading) {
    uploadStatus.textContent = 'Finished. Choose an MP4 to run another.';
  }

  const now = performance.now();
  status.recent_events.forEach((decision, index) => {
    const key = decision.track_id === null ?
      'untracked-' + decision.decision_frame + '-' + decision.class + '-' +
        (decision.bbox_xyxy || []).join(',') :
      decision.track_id;
    if (seenDecisions.has(key)) return;
    seenDecisions.add(key);
    const stagger = status.finished ?
      (status.recent_events.length - 1 - index) * 1400 : 0;
    items.set(key, {label: decision.class, lane: decision.lane, born: now - stagger});
  });
  for (const [key, item] of items) {
    if (now - item.born > 7000) items.delete(key);
  }
  lanes = [...new Set(['review', ...status.recent_events.map(e => e.lane)])].slice(0, 5);

  $('rows').innerHTML = status.recent_events.slice(-20).reverse().map(e =>
    '<div class="row"><span>#' + escapeHtml(e.track_id ?? '?') +
    '</span><span>' + escapeHtml(e.class) +
    (e.reason ? ', ' + escapeHtml(e.reason.replaceAll('_', ' ')) : '') +
    '</span><span>' + Math.round(e.confidence * 100) +
    '%</span><b>' + escapeHtml(e.lane) + '</b></div>'
  ).join('') || '<p>Waiting for detections…</p>';
}

uploadForm.addEventListener('submit', event => {
  event.preventDefault();
  const file = uploadInput.files[0];
  if (!file) return;
  if (!file.name.toLowerCase().endsWith('.mp4')) {
    uploadStatus.textContent = 'Choose an MP4 video.';
    return;
  }
  if (file.size > 200 * 1024 * 1024) {
    uploadStatus.textContent = 'The video exceeds the 200 MiB limit.';
    return;
  }

  uploading = true;
  uploadButton.disabled = true;
  uploadStatus.textContent = 'Uploading ' + file.name + '…';
  const request = new XMLHttpRequest();
  request.open('POST', '/api/upload-video');
  request.setRequestHeader('Content-Type', 'video/mp4');
  request.upload.onprogress = event => {
    if (event.lengthComputable) {
      uploadStatus.textContent = 'Uploading ' + file.name + ': ' +
        Math.round(100 * event.loaded / event.total) + '%';
    }
  };
  request.onload = () => {
    uploading = false;
    if (request.status === 202) {
      uploadStatus.textContent = 'Upload complete. The Jetson is processing ' + file.name + '.';
      uploadInput.value = '';
    } else {
      let message = 'Upload failed.';
      try { message = JSON.parse(request.responseText).detail || message; } catch (_) {}
      uploadStatus.textContent = message;
      uploadButton.disabled = false;
    }
  };
  request.onerror = () => {
    uploading = false;
    uploadStatus.textContent = 'Upload failed. Check the dashboard connection.';
    uploadButton.disabled = false;
  };
  request.send(file);
});

imageForm.addEventListener('submit', event => {
  event.preventDefault();
  const file = imageInput.files[0];
  if (!file) return;
  const extension = file.name.toLowerCase().split('.').pop();
  const mediaType = extension === 'png' ? 'image/png' :
    ['jpg', 'jpeg'].includes(extension) ? 'image/jpeg' : null;
  if (!mediaType) {
    imageStatus.textContent = 'Choose a JPEG or PNG image.';
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    imageStatus.textContent = 'The image exceeds the 10 MiB limit.';
    return;
  }

  imageUploading = true;
  imageButton.disabled = true;
  uploadButton.disabled = true;
  $('image-result').hidden = true;
  imageStatus.textContent = 'Uploading ' + file.name + '…';
  const request = new XMLHttpRequest();
  request.open('POST', '/api/upload-image');
  request.setRequestHeader('Content-Type', mediaType);
  request.upload.onprogress = event => {
    if (event.lengthComputable) {
      imageStatus.textContent = 'Uploading ' + file.name + ': ' +
        Math.round(100 * event.loaded / event.total) + '%';
    }
  };
  request.onload = () => {
    imageUploading = false;
    if (request.status === 200) {
      const result = JSON.parse(request.responseText);
      $('image-preview').src = 'data:image/jpeg;base64,' + result.annotated_jpeg_base64;
      $('image-summary').textContent = result.detections.length +
        ' items found, ' + result.inference_ms + ' ms';
      $('image-detections').innerHTML = result.detections.map(d =>
        '<div class="image-detection"><span>' + escapeHtml(d.class) +
        ', score ' + Number(d.confidence).toFixed(2) +
        '</span><b>' + escapeHtml(d.lane) + '</b></div>'
      ).join('') || '<p>No items detected above the configured score threshold.</p>';
      $('image-result').hidden = false;
      imageStatus.textContent = 'Analysis complete. Your photo was not saved.';
      imageInput.value = '';
    } else {
      let message = 'Image analysis failed.';
      try { message = JSON.parse(request.responseText).detail || message; } catch (_) {}
      imageStatus.textContent = message;
    }
    imageButton.disabled = false;
    uploadButton.disabled = false;
  };
  request.onerror = () => {
    imageUploading = false;
    imageStatus.textContent = 'Image upload failed. Check the dashboard connection.';
    imageButton.disabled = false;
    uploadButton.disabled = false;
  };
  request.send(file);
});

const feed = new EventSource('/api/events');
feed.onmessage = event => update(JSON.parse(event.data));
feed.onerror = () => { $('state').textContent = 'Reconnecting'; };

function draw() {
  const width = canvas.width;
  const now = performance.now();
  ctx.clearRect(0, 0, width, canvas.height);
  ctx.fillStyle = '#eef2f6';
  ctx.fillRect(0, 60, width, 130);
  ctx.strokeStyle = '#c3ccd6';
  ctx.lineWidth = 2;
  for (let x = 30; x < width; x += 60) {
    ctx.beginPath();
    ctx.moveTo(x, 60);
    ctx.lineTo(x, 190);
    ctx.stroke();
  }
  const slot = width / lanes.length;
  ctx.textAlign = 'center';
  lanes.forEach((lane, index) => {
    ctx.strokeStyle = '#17202a';
    ctx.strokeRect(index * slot + 8, 290, slot - 16, 110);
    ctx.fillStyle = '#17202a';
    ctx.font = '600 26px sans-serif';
    ctx.fillText(lane, (index + .5) * slot, 385);
  });
  for (const item of items.values()) {
    const age = (now - item.born) / 7000;
    if (age > 1 || age < 0) continue;
    const target = (Math.max(0, lanes.indexOf(item.lane)) + .5) * slot;
    const x = 20 + Math.min(age * 1.7, 1) * (target - 20);
    const y = 125 + (age > .6 ? (age - .6) * 500 : 0);
    ctx.fillStyle = item.lane === 'review' ? '#a34a00' : '#1d5fc4';
    ctx.beginPath();
    ctx.arc(x, y, 17, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#17202a';
    ctx.font = '20px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(item.label.slice(0, 18), x + 24, y + 7);
    ctx.textAlign = 'center';
  }
  requestAnimationFrame(draw);
}
draw();
