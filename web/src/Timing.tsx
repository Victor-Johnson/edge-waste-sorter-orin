import timing from './data/timing.json';

const rows = [
  { name: 'The model alone', note: 'generated input, nothing else running', ms: timing.engineMs, fps: null },
  { name: 'A real video frame', note: 'plus decoding, drawing and encoding', ms: timing.videoMs, fps: timing.videoFps },
  { name: 'Following items too', note: 'plus tracking between frames', ms: timing.trackedMs, fps: timing.trackedFps },
];

export function Timing() {
  return (
    <section>
      <h2>The model is less than a quarter of the wait</h2>
      <div>
      <p>It would be easy to quote the first bar and stop there. By the time the system has read a frame,
        followed every item and drawn the result, each frame takes more than four times as long.</p>
      <figure className="wide">
        <div className="bars">
          {rows.map((r) => (
            <div key={r.name}>
              <div className="name">{r.name}<span>{r.note}</span></div>
              <div className="track"><div className="bar" style={{ width: `${(r.ms / timing.trackedMs) * 62}%` }} />
                <span><strong>{r.ms.toFixed(0)} ms</strong>{r.fps && `, ${r.fps.toFixed(0)} fps`}</span></div>
            </div>
          ))}
        </div>
        <figcaption>Average time per frame on the Jetson Orin Nano at its 15 W setting. One run each,
          without sending video over a network.</figcaption>
      </figure>
      <p>I profiled the tracker to see why it was slow. Of its {timing.trackerMs.toFixed(0)} ms,
        {' '}{timing.gmcMs.toFixed(0)} ms went on correcting for camera movement, and a camera over a belt
        doesn't move. Switching that off cut tracking to {timing.trackerNoGmcMs.toFixed(0)} ms. On the one
        real belt clip I checked, it gave every item the same ID as before. That is encouraging, though one
        clip isn't enough to make it the default.</p>
      </div>
    </section>
  );
}
