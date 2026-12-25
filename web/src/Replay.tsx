import { useEffect, useRef, useState } from 'react';
import replay from './data/replay.json';

type Box = [id: number, x1: number, y1: number, x2: number, y2: number];
const frames = replay.frames as unknown as Record<string, Box[]>;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const reasons: Record<string, string> = {
  track_disappeared: 'lost sight of it',
  low_confidence: 'its scores stayed low',
  stable_material_evidence: 'three matching looks in a row',
};
const things: Record<string, string> = {
  'bottle-blue5l': 'Large bottle', 'bottle-green': 'Green bottle', 'bottle-transp': 'Clear bottle',
};
const seconds = (frame: number) => (frame - 1) / replay.fps;

export function Replay({ children }: { children: React.ReactNode }) {
  const video = useRef<HTMLVideoElement>(null);
  const [frame, setFrame] = useState(1);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    const player = video.current!;
    const read = (time: number) => setFrame(Math.min(275, Math.round(time * replay.fps) + 1));
    const seeked = () => read(player.currentTime);
    player.addEventListener('seeked', seeked);
    if (still) player.currentTime = seconds(245) + 0.01;
    if (!('requestVideoFrameCallback' in player)) {
      const timer = setInterval(seeked, 33);
      return () => { clearInterval(timer); (player as HTMLVideoElement).removeEventListener('seeked', seeked); };
    }
    let handle = 0;
    const tick: VideoFrameRequestCallback = (_, meta) => {
      read(meta.mediaTime);
      handle = player.requestVideoFrameCallback(tick);
    };
    handle = player.requestVideoFrameCallback(tick);
    return () => { player.cancelVideoFrameCallback(handle); player.removeEventListener('seeked', seeked); };
  }, []);

  const outcome = (id: number) => replay.decisions.find((d) => d.id === id && d.frame <= frame);
  const jump = (target: number) => {
    video.current!.pause();
    video.current!.currentTime = seconds(target) + 0.01;
  };
  const toggle = () => { if (video.current!.paused) void video.current!.play(); else video.current!.pause(); };

  return (
    <div className="hero">
      <div className="intro">
        {children}
        <div className="log">
          <h2>What it decided in this clip</h2>
          <ol>
            {replay.decisions.map((d) => (
              <li key={d.id} className={d.frame <= frame ? 'past' : ''}>
                <button type="button" onClick={() => jump(d.frame)}
                  aria-label={`Jump to ${seconds(d.frame).toFixed(1)} seconds: ${things[d.class]}, ${d.lane === 'review' ? 'ask a person' : 'sort as plastic'}, ${reasons[d.reason]}`}>
                  <time>{seconds(d.frame).toFixed(1)}s</time>
                  <span className={d.lane === 'review' ? 'ask' : 'sort'}>
                    {d.lane === 'review' ? 'Ask a person' : 'Sort as plastic'}</span>
                  <span className="why">{things[d.class]}: {reasons[d.reason]}</span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      </div>
      <figure>
        <div className="photo belt">
          <video ref={video} src="/media/belt.mp4" poster="/media/belt-poster.jpg" width={608} height={1080}
            autoPlay={!still} loop muted playsInline preload="auto" aria-label="Recycling belt with detected items boxed"
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} />
          <svg viewBox="0 0 720 1280" aria-hidden="true">
            {(frames[frame] ?? []).map(([id, x1, y1, x2, y2]) => {
              const decided = outcome(id);
              const kind = !decided ? 'other' : decided.lane === 'review' ? 'ask' : 'focus';
              const word = !decided ? 'looking' : decided.lane === 'review' ? 'ask a person' : 'plastic';
              const below = id === 7;
              return (
                <g key={id} className={kind}>
                  <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} />
                  <text x={Math.min(x1 + 4, 510)} y={below ? y2 + 36 : Math.max(y1 - 12, 36)}>{word}</text>
                </g>
              );
            })}
          </svg>
          <button type="button" className="play" onClick={toggle}>{playing ? 'Pause' : 'Play'}</button>
        </div>
        <figcaption>Boxes and decisions recorded on the Jetson, replayed over the original clip.
          It misses most of this pile, which is part of the story below.</figcaption>
      </figure>
    </div>
  );
}
