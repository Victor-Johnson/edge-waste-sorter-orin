import study from './data/study.json';
import timing from './data/timing.json';
import { RiskCurve } from './RiskCurve';

const FILES = 'https://github.com/Victor-Johnson/edge-waste-sorter-orin/blob/main/';
const percent = (v: number) => `${Math.round(v * 100)}%`;
const video = timing.videoMs - timing.engineMs, tracking = timing.trackedMs - timing.videoMs;
const parts = [
  { ms: timing.engineMs, name: 'Running the model (inference)', kind: 'model' },
  { ms: video, name: 'Reading and saving the video', kind: 'video' },
  { ms: tracking, name: 'Following each item (tracking)', kind: 'track' },
];
const code = [
  ['The study rules, fixed before I scored anything', 'configs/risk_study.yaml'],
  ['Exporting from PyTorch to ONNX', 'host/export/export_onnx.py'],
  ['When the Jetson decides and when it asks', 'edge/pipeline/policy.py'],
  ['Refusing to start with the wrong model', 'edge/pipeline/manifest.py'],
  ['Every measurement, including the bad ones', 'EVIDENCE.md'],
];

export function Risk() {
  const at = study.curve.find((p) => p.t === study.chosen)!;
  return (
    <section className="inside pair">
      <div>
        <h2>Only 1 wrong in {at.correct + at.wrong}. Can you trust that?</h2>
        <p>Partly. My target was an error rate of 2% or less, and it got {(at.rate * 100).toFixed(1)}%. But this was one test, and luck
          plays a part. The 95% confidence interval, the range the true rate could plausibly sit in, runs
          from {(at.ci[0] * 100).toFixed(0)} to {(at.ci[1] * 100).toFixed(1)}%.</p>
        <p>I also had to fix its confidence. The model's raw scores were off by about {(study.calibrationError.raw * 100).toFixed(0)} points
          from how often it was really right. Adjusting them to match, called calibration, cut that
          to about {(study.calibrationError.calibrated * 100).toFixed(0)}.</p>
        <p>Most of this waste is plastic, so one overall score would hide how it does on everything else.
          Cartons and metal are the weak spots, because the model often fails to detect them.</p>
        <table>
          <thead><tr><th>Material</th><th>Items</th><th>Detected</th><th>Sorted by itself</th></tr></thead>
          <tbody>{study.materials.map((m) => (
            <tr key={m.name}><th scope="row">{m.name}</th><td>{m.labelled}</td>
              <td>{percent(m.detected / m.labelled)}</td><td>{percent(m.routed / m.labelled)}</td></tr>))}</tbody>
        </table>
        <p>It also wanted to sort {at.unlabelled} things that have no label, meaning no right answer to check against. Some are
          mistakes. Others are real items the dataset left out.</p>
        <details>
          <summary>How I ran the test</summary>
          <p className="small">Half the photos chose the {percent(study.chosen)} threshold and the other {study.images.heldout} tested it, with photos from the
            same ten minutes kept on the same side. That stops near-identical shots from
            making the result look better than it is. The interval is a bootstrap over those ten-minute groups, and the
            calibration is logistic. One error is too few to pin a rate down.</p>
        </details>
      </div>
      <RiskCurve />
    </section>
  );
}

export function Timing() {
  return (
    <section className="inside">
      <h2>The model is the quick part</h2>
      <p>I converted the model to TensorRT, NVIDIA's format for running models fast on its own chips. With
        everything switched on, the Jetson gets through about {timing.trackedFps.toFixed(0)} frames a second. Each frame takes {timing.trackedMs.toFixed(0)} milliseconds (ms), and only {timing.engineMs.toFixed(0)} of those are the model:</p>
      <div className="frame" role="img" aria-label={parts.map((p) => `${p.name}, about ${p.ms.toFixed(0)} milliseconds`).join('. ')}>
        {parts.map((p) => <div key={p.kind} className={p.kind} style={{ flexGrow: p.ms }}><b>{p.ms.toFixed(0)} ms</b><span>{p.name}</span></div>)}
      </div>
      <div className="pair">
        <p>Most of the tracking time went on camera-motion compensation, which corrects for a camera that moves. One
          fixed above a belt doesn't, so I tried turning it off. Tracking dropped from {timing.trackerMs.toFixed(0)} ms
          to {timing.trackerNoGmcMs.toFixed(0)}, and it still followed every item in my video the same way. I'd want to see that on
          more than one video before relying on it.</p>
        <details>
          <summary>How I timed it</summary>
          <p className="small">Jetson Orin Nano at 15 W, YOLO26m in TensorRT FP16, BoT-SORT tracking. Camera-motion compensation
            took {timing.gmcMs.toFixed(0)} ms of the tracker's {timing.trackerMs.toFixed(0)}. The three parts come from separate runs, one each, so the split is approximate.</p>
        </details>
      </div>
    </section>
  );
}

export function End() {
  return (
    <section className="inside pair end">
      <div>
        <h2>What it can't do yet</h2>
        <p>Nothing is physically sorted. It only says where an item should go, and no machine is attached. It has
          worked on recorded video, never a live camera.</p>
        <p>The wall of photos tests one picture of each item. On video, the system checks several frames before
          deciding, and I haven't measured how often that goes wrong. That's next, and it means labelling a
          longer video by hand. After that I'll try INT8, a smaller version of the model that stores its numbers
          less precisely to run faster.</p>
      </div>
      <div>
        <h2>Read the code</h2>
        <ul>{code.map(([text, path]) => <li key={path}><a href={FILES + path}>{text}</a></li>)}</ul>
        <p className="small">Belt
          video by <a href="https://www.pexels.com/video/people-working-in-sorting-plastic-bottles-13662401/">Peter Hanzo</a>,
          item photos from <a href="https://github.com/AIRI-Institute/WaRP">WaRP</a>. Code under AGPL-3.0.</p>
      </div>
    </section>
  );
}
