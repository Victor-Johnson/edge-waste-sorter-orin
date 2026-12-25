import { useEffect, useRef, useState } from 'react';
import type { Found } from './detector/decode';

const MAX_SIDE = 1920;
type State =
  | { step: 'idle' } | { step: 'busy'; text: string; progress?: number }
  | { step: 'done'; found: Found[]; ms: number; backend: string } | { step: 'error'; text: string };
const words: Record<string, string> = { transp: 'clear', transparent: 'clear', blue5l: 'large blue',
  multicolor: 'multicoloured', multicolorv: 'multicoloured', color: 'coloured' };
function plain(name: string) {
  if (name === 'cans') return 'a can';
  if (name === 'canister') return 'a canister';
  const [kind, type, full] = name.split('-');
  if (type === 'cardboard') return `a ${kind} carton`;
  if (name === 'detergent-box') return 'a detergent box';
  const noun = { bottle: 'bottle', detergent: 'detergent bottle', glass: 'glass bottle' }[kind] ?? kind;
  return `${full ? 'an uncrushed' : 'a'} ${words[type] ?? type} ${noun}`;
}

export function TryIt() {
  const [photo, setPhoto] = useState<{ url: string; width: number; height: number } | null>(null);
  const [state, setState] = useState<State>({ step: 'idle' });
  const [source, setSource] = useState('/media/belt.mp4');
  const [length, setLength] = useState(0);
  const [moment, setMoment] = useState(5.8);
  const clip = useRef<HTMLVideoElement>(null);
  const worker = useRef<Worker | null>(null);
  useEffect(() => () => worker.current?.terminate(), []);
  useEffect(() => () => { if (photo) URL.revokeObjectURL(photo.url); }, [photo]);

  useEffect(() => () => { if (source.startsWith('blob:')) URL.revokeObjectURL(source); }, [source]);

  function seek(time: number) {
    setMoment(time);
    if (clip.current) clip.current.currentTime = time;
  }
  function choose(file: File) {
    if (file.type.startsWith('video/')) {
      setLength(0); setPhoto(null); setState({ step: 'idle' });
      setSource(URL.createObjectURL(file));
    } else void look(file);
  }

  async function look(input: Blob | HTMLVideoElement) {
    try {
      setState({ step: 'busy', text: 'Opening the picture' });
      if (input instanceof HTMLVideoElement && input.seeking) {
        await new Promise((done) => input.addEventListener('seeked', done, { once: true }));
      }
      const image = await createImageBitmap(input);
      const shrink = Math.min(1, MAX_SIDE / Math.max(image.width, image.height));
      const width = Math.round(image.width * shrink), height = Math.round(image.height * shrink);
      const canvas = document.createElement('canvas');
      canvas.width = width; canvas.height = height;
      const context = canvas.getContext('2d', { willReadFrequently: true })!;
      context.drawImage(image, 0, 0, width, height);
      const shown = await new Promise<Blob | null>((done) => canvas.toBlob(done, 'image/jpeg', 0.9));
      setPhoto({ url: URL.createObjectURL(shown!), width, height });
      const pixels = context.getImageData(0, 0, width, height).data;
      if (!worker.current) {
        worker.current = new Worker(new URL('./detector/worker.ts', import.meta.url), { type: 'module' });
        worker.current.onerror = () => setState({ step: 'error', text: 'This browser could not start the detector.' });
        worker.current.onmessage = ({ data }) => {
          if (data.type === 'progress') {
            setState({ step: 'busy', text: `Downloading the model, ${(data.received / 1e6).toFixed(0)} MB so far`,
              progress: data.total ? data.received / data.total : undefined });
          } else if (data.type === 'preparing') setState({ step: 'busy', text: 'Getting the model ready' });
          else if (data.type === 'looking') setState({ step: 'busy', text: 'Looking for waste' });
          else if (data.type === 'done') setState({ step: 'done', ...data });
          else setState({ step: 'error', text: data.message });
        };
      }
      worker.current.postMessage({ pixels, width, height }, [pixels.buffer]);
    } catch {
      setState({ step: 'error', text: 'That file could not be opened. Try a JPEG, PNG or MP4.' });
    }
  }
  const busy = state.step === 'busy';
  const found = state.step === 'done' ? state.found.slice(0, 20) : [];
  return (
    <section id="try">
      <h2>Run it yourself</h2>
      <div>
      <p>This is the same detector, running inside your browser. Pick any moment in the belt clip, or use
        your own photo or video. Nothing you choose leaves your device. The first run downloads about 50 MB.</p>
      <div className="wide">
        <div className="picker">
          <video ref={clip} src={source} width={608} height={1080} muted playsInline preload="auto"
            aria-label="Video to choose a frame from"
            onError={() => setState({ step: 'error', text: 'This browser cannot play that video. Try an MP4.' })}
            onLoadedMetadata={(e) => { const at = Math.min(5.8, e.currentTarget.duration * 0.7); setLength(e.currentTarget.duration); seek(at); }} />
          <div>
            <label htmlFor="moment">Moment in the video: <strong>{moment.toFixed(1)}s</strong></label>
            <input id="moment" type="range" min={0} max={Math.max(0, length - 0.05)} step={0.1} value={moment}
              disabled={busy} onChange={(e) => seek(Number(e.target.value))} />
            <div className="tabs">
              <button type="button" className="main" disabled={busy || !length} onClick={() => void look(clip.current!)}>
                Run the model on this frame</button>
              <label className={`file${busy ? ' off' : ''}`}>Use my own photo or video
                <input type="file" accept="image/*,video/*" disabled={busy}
                  onChange={(e) => { const f = e.target.files?.[0]; if (f) choose(f); e.target.value = ''; }} />
              </label>
            </div>
            <p className="small">It learned from crushed packaging on a conveyor, so a tidy kitchen may
              confuse it. Each run looks at one frame, without the tracking used on the Jetson.</p>
          </div>
        </div>
        <p role="status">
          {state.step === 'busy' && state.text}
          {state.step === 'error' && state.text}
          {state.step === 'done' && (state.found.length
            ? `Found ${state.found.length}. It would sort ${state.found.filter((f) => f.decides).length} and ask about the rest. Took ${(state.ms / 1000).toFixed(1)} s on your ${state.backend}, not on the Jetson.`
            : 'It found nothing it recognises in this picture.')}
        </p>
        {busy && state.progress !== undefined && <progress value={state.progress} aria-label="Model download" />}
        {photo && (
          <div className="result">
            <div className="photo own">
              <img src={photo.url} width={photo.width} height={photo.height} alt="The picture the model looked at" />
              <svg viewBox={`0 0 ${photo.width} ${photo.height}`} aria-hidden="true">
                {found.map((f, i) => (
                  <g key={i} className={f.decides ? 'focus' : 'other'}
                    style={{ '--u': Math.max(photo.width, photo.height) / 1280 } as React.CSSProperties}>
                    <rect x={f.box[0]} y={f.box[1]} width={f.box[2] - f.box[0]} height={f.box[3] - f.box[1]} />
                    <text x={f.box[0] + 4} y={Math.max(f.box[1] - 8, 28)}>{i + 1}</text>
                  </g>
                ))}
              </svg>
            </div>
            {found.length > 0 && (
              <ol>{found.map((f, i) => (
                <li key={i}><strong>{f.decides ? `Sort as ${f.material}` : 'Ask a person'}</strong>
                  <span>looks like {plain(f.className)}, {Math.round(f.sure * 100)}% sure</span></li>
              ))}</ol>
            )}
          </div>
        )}
      </div>
      </div>
    </section>
  );
}
