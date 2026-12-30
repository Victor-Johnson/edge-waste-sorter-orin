import { useEffect, useRef, useState } from 'react';
import replay from './data/replay.json';
import type { Found } from './detector/decode';
import { plain } from './names';

const CLIP = '/media/belt.mp4';
const MAX_SIDE = 1920;
type Box = [id: number, x1: number, y1: number, x2: number, y2: number];
type Run = { step: 'idle' } | { step: 'busy'; text: string; progress?: number }
  | { step: 'done'; found: Found[]; ms: number; backend: string; width: number; height: number }
  | { step: 'error'; text: string };
const frames = replay.frames as unknown as Record<string, Box[]>;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const seconds = (frame: number) => (frame - 1) / replay.fps;
const story: Record<number, string> = {
  1: 'Loses sight of the big bottle, so it asks a person.',
  2: 'Not sure about a green bottle, so it asks.',
  7: 'Sees the big bottle again, gives it a new ID, and says plastic.',
  8: 'Not sure about a clear bottle, so it asks.',
  11: 'Not sure about another clear bottle, so it asks.',
};

const samples = [
  { name: 'easy', title: 'Spread out', note: 'Items lying apart are the easiest case.' },
  { name: 'cans', title: 'Cans and bottles', note: 'A mix of materials, some of them touching.' },
  { name: 'glass', title: 'Glass', note: 'There are three glass bottles here. It is sure about two. It takes the third for plastic, but its confidence is so low that it asks a person.' },
  { name: 'pile', title: 'Messy pile', note: 'Dirty, overlapping items. Here it asks a person about half of what it finds.' },
  { name: 'mistake', title: 'The mistake', note: 'This is the one it gets wrong. The white bottle with the red cap is plastic, but the model is sure it is a milk carton.' },
];
type Sample = typeof samples[number];
const hevc = 'This browser cannot show that video. iPhone videos often use HEVC, which many browsers cannot open. Try an H.264 MP4.';
function outcome(found: Found[]) {
  const sorted = found.filter((f) => f.decides).length;
  if (sorted === found.length) return `It would sort ${sorted === 1 ? 'it' : 'all of them'} by itself.`;
  if (!sorted) return `It isn't sure enough to sort ${found.length === 1 ? 'it' : 'any of them'}, so it would ask a person.`;
  return `It would sort ${sorted} by itself and ask a person about the rest.`;
}
const isVideo = (file: File) => file.type.startsWith('video/') || /\.(mp4|mov|m4v|webm)$/i.test(file.name);
const cannotOpen = (file: File) => (/\.hei[cf]$/i.test(file.name) || /hei[cf]/.test(file.type)
  ? 'This browser cannot open iPhone HEIC photos. Save it as a JPEG, or take a screenshot of it, and try again.'
  : 'That file could not be opened. Try a JPEG, PNG or MP4.');

export function Belt({ detector }: { detector: boolean }) {
  const video = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const worker = useRef<Worker | null>(null);
  const size = useRef({ width: 0, height: 0 });
  const [source, setSource] = useState(CLIP);
  const [photo, setPhoto] = useState<string | null>(null);
  const [wide, setWide] = useState(false);
  const [sample, setSample] = useState<Sample | null>(null);
  const [time, setTime] = useState(0);
  const [length, setLength] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [run, setRun] = useState<Run>({ step: 'idle' });
  const mine = source === CLIP && !photo;
  const busy = run.step === 'busy';
  const frame = Math.min(275, Math.round(time * replay.fps) + 1);

  useEffect(() => () => worker.current?.terminate(), []);
  useEffect(() => () => { if (photo) URL.revokeObjectURL(photo); }, [photo]);
  useEffect(() => () => { if (source !== CLIP) URL.revokeObjectURL(source); }, [source]);
  useEffect(() => {
    const player = video.current!;
    const read = () => setTime(player.currentTime);
    player.addEventListener('seeked', read);
    if (!('requestVideoFrameCallback' in player)) {
      const timer = setInterval(read, 33);
      return () => { clearInterval(timer); (player as HTMLVideoElement).removeEventListener('seeked', read); };
    }
    const tick: VideoFrameRequestCallback = (_, meta) => { setTime(meta.mediaTime); handle = player.requestVideoFrameCallback(tick); };
    let handle = player.requestVideoFrameCallback(tick);
    return () => { player.cancelVideoFrameCallback(handle); player.removeEventListener('seeked', read); };
  }, []);

  // On a phone the buttons sit well below the picture, so bring the picture back into view.
  useEffect(() => {
    if (busy && stage.current!.getBoundingClientRect().bottom < 200) {
      stage.current!.scrollIntoView({ behavior: still ? 'auto' : 'smooth' });
    }
  }, [busy]);

  function seek(to: number) {
    video.current!.pause();
    video.current!.currentTime = to;
    setTime(to); setRun({ step: 'idle' });
  }
  function toggle() {
    if (!video.current!.paused) return video.current!.pause();
    setRun({ step: 'idle' });
    void video.current!.play();
  }
  function reset() { setPhoto(null); setSample(null); setSource(CLIP); setRun({ step: 'idle' }); }
  function choose(file: File) {
    video.current!.pause();
    setSample(null);
    if (isVideo(file)) { setPhoto(null); setRun({ step: 'idle' }); setSource(URL.createObjectURL(file)); }
    else { setPhoto(URL.createObjectURL(file)); void look(file); }
  }
  async function pick(next: Sample) {
    video.current!.pause();
    setSample(next);
    setPhoto(`/samples/${next.name}.jpg`);
    setRun({ step: 'busy', text: 'Opening the picture' });
    try {
      const response = await fetch(`/samples/${next.name}.jpg`);
      if (!response.ok) throw new Error();
      await look(await response.blob());
    } catch { setRun({ step: 'error', text: 'That photo could not be downloaded. Please try again.' }); }
  }

  async function look(input: Blob | HTMLVideoElement) {
    try {
      if (input instanceof HTMLVideoElement) input.pause();
      setRun({ step: 'busy', text: 'Opening the picture' });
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
      const pixels = context.getImageData(0, 0, width, height).data;
      size.current = { width, height };
      if (!worker.current) {
        worker.current = new Worker(new URL('./detector/worker.ts', import.meta.url), { type: 'module' });
        worker.current.onerror = () => setRun({ step: 'error', text: 'This browser could not start the model.' });
        worker.current.onmessage = ({ data }) => {
          if (data.type === 'progress') {
            setRun({ step: 'busy', text: `Downloading the model, ${(data.received / 1e6).toFixed(0)} MB so far`,
              progress: data.total ? data.received / data.total : undefined });
          } else if (data.type === 'preparing') setRun({ step: 'busy', text: 'Getting the model ready' });
          else if (data.type === 'looking') setRun({ step: 'busy', text: 'Looking for waste' });
          else if (data.type === 'done') setRun({ step: 'done', ...data, ...size.current });
          else setRun({ step: 'error', text: data.message });
        };
      }
      worker.current.postMessage({ pixels, width, height }, [pixels.buffer]);
    } catch {
      if (input instanceof HTMLVideoElement) return setRun({ step: 'error', text: 'That frame could not be read. Try another moment.' });
      setPhoto(null); setSample(null);
      setRun({ step: 'error', text: input instanceof File ? cannotOpen(input) : 'That photo could not be opened.' });
    }
  }

  const found = run.step === 'done' ? run.found.slice(0, 20) : [];
  const unit = run.step === 'done' ? Math.max(run.width / 900, run.height / 1280) : 1;
  return (
    <section className="belt" id="belt">
      <div className={`inside${photo && wide ? ' wide' : ''}`}>
        <div className="stage" ref={stage}>
          <video ref={video} src={source} poster={source === CLIP ? '/media/belt-poster.jpg' : undefined} hidden={!!photo}
            width={608} height={1080} autoPlay={!still && source === CLIP} loop muted playsInline preload="auto"
            aria-label="Recycling belt" onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
            onLoadedMetadata={(e) => {
              setLength(e.currentTarget.duration);
              if (!e.currentTarget.videoWidth) { setSource(CLIP); setRun({ step: 'error', text: hevc }); }
            }}
            onError={() => {
              if (source !== CLIP) setSource(CLIP);
              setRun({ step: 'error', text: source === CLIP ? 'This browser cannot play the belt video.'
                : hevc });
            }} />
          {photo && <img src={photo} alt={sample ? 'Waste on a recycling belt' : 'Your photo'}
            onLoad={(e) => setWide(e.currentTarget.naturalWidth > e.currentTarget.naturalHeight)} />}
          {run.step === 'done' ? (
            <svg viewBox={`0 0 ${run.width} ${run.height}`} aria-hidden="true" style={{ '--u': unit } as React.CSSProperties}>
              {found.map((f, i) => (
                <g key={i} className={f.decides ? 'sort' : 'ask'}>
                  <rect x={f.box[0]} y={f.box[1]} width={f.box[2] - f.box[0]} height={f.box[3] - f.box[1]} />
                </g>
              ))}
              {found.map((f, i) => (
                <g key={i} className={f.decides ? 'sort' : 'ask'}>
                  <text x={f.box[0] + 6 * unit} y={Math.max(f.box[1] - 10 * unit, 34 * unit)}>{i + 1}</text>
                </g>
              ))}
            </svg>
          ) : mine && !busy && (
            <svg viewBox="0 0 720 1280" aria-hidden="true">
              {(frames[frame] ?? []).map(([id, x1, y1, x2, y2]) => {
                const decided = replay.decisions.find((d) => d.id === id && d.frame <= frame);
                const kind = !decided ? 'look' : decided.lane === 'review' ? 'ask' : 'sort';
                return (
                  <g key={id} className={kind}>
                    <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} />
                    <text x={Math.min(x1 + 4, 510)} y={id === 7 ? y2 + 36 : Math.max(y1 - 12, 36)}>
                      {{ look: 'looking', ask: 'ask a person', sort: 'plastic' }[kind]}</text>
                  </g>
                );
              })}
            </svg>
          )}
        </div>

        <div className="desk">
          {photo ? <>
            <h2>{sample ? sample.title : 'Your photo'}</h2>
            {sample && <p>{sample.note}</p>}
          </> : <>
            <h2>On a moving belt, one bottle got two answers</h2>
            <p>On video, a tracker gives each item an ID so the system knows it's the same one from frame to
              frame. Here it lost the big bottle, found it six seconds later and gave it a new ID. So one bottle
              got two answers: ask a person, then sort as plastic.</p>
            <p>I tried a duplicate check that treats overlapping bottles as the same one. It worked here, but it could
              also merge two real bottles, so I've left it off until I can test it properly.</p>
          </>}

          {!photo && <div className="time">
            <button type="button" onClick={toggle} disabled={busy}>{playing ? 'Pause' : 'Play'}</button>
            <input type="range" aria-label="Position in the video" min={0} max={Math.max(0.1, length - 0.05)} step={0.01} value={time}
              aria-valuetext={`${time.toFixed(1)} seconds`} disabled={busy} onChange={(e) => seek(Number(e.target.value))} />
            <span>{time.toFixed(1)}s</span>
          </div>}

          <p role="status">
            {(run.step === 'busy' || run.step === 'error') && run.text}
            {run.step === 'done' && (run.found.length
              ? `Found ${run.found.length}. ${outcome(run.found)} That took ${(run.ms / 1000).toFixed(1)} s on your own ${run.backend}.`
              : 'It found nothing it recognises. That is common with clean or household items, because it learned from crushed waste on a belt.')}
          </p>
          {run.step === 'busy' && run.progress !== undefined && <progress value={run.progress} aria-label="Model download" />}
          {run.step === 'idle' && mine && (
            <ol className="log">
              {replay.decisions.map((d) => (
                <li key={d.id} className={d.frame <= frame ? 'past' : ''}>
                  <button type="button" onClick={() => seek(seconds(d.frame) + 0.01)}>
                    <time>{seconds(d.frame).toFixed(1)}s</time><span>{story[d.id]}</span></button>
                </li>
              ))}
            </ol>
          )}
          {found.length > 0 && (
            <ol className="found">{found.map((f, i) => (
              <li key={i}><b>{f.decides ? `Sort as ${f.material}` : 'Ask a person'}</b>{' '}
                {plain(f.className)}, {Math.floor(f.sure * 100)}% sure</li>))}</ol>
          )}

          {detector && <div className="own">
            <h3>Now try it yourself</h3>
            <p>Pick a photo from the test set, or pause the video and run the model on that frame. It runs inside
              your browser. The first run downloads about 50 MB.</p>
            <ul className="samples">{samples.map((item) => (
              <li key={item.name}><button type="button" disabled={busy} aria-pressed={sample === item} onClick={() => void pick(item)}>
                <img src={`/samples/${item.name}-small.webp`} width={320} height={180} alt="" loading="lazy" />{item.title}</button></li>))}
            </ul>
            <div className="row">
              {!photo && <button type="button" className="go" disabled={busy || !length} onClick={() => void look(video.current!)}>
                Run the model on this frame</button>}
              {(photo || source !== CLIP) && <button type="button" disabled={busy} onClick={reset}>Back to the belt video</button>}
            </div>
            <p className="mine">You can also use your own. The model learned from crushed waste on a belt, so a clean bottle on your
              kitchen table will probably confuse it. When that happens, it should ask a person rather than guess.
              Your files stay on your device.</p>
            <label className={`file${busy ? ' off' : ''}`}>Use my own photo or video
              <input type="file" accept="image/*,video/*" disabled={busy}
                onChange={(e) => { const f = e.target.files?.[0]; if (f) choose(f); e.target.value = ''; }} /></label>
          </div>}
        </div>
      </div>
    </section>
  );
}
