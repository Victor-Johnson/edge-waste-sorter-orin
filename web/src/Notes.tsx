import study from './data/study.json';
import timing from './data/timing.json';
import { RiskCurve } from './RiskCurve';

const FILES = 'https://github.com/Victor-Johnson/edge-waste-sorter-orin/blob/main/';
const percent = (v: number) => `${Math.round(v * 100)}%`;
const video = timing.videoMs - timing.engineMs, tracking = timing.trackedMs - timing.videoMs;
const parts = [
  { ms: timing.engineMs, name: 'The model', kind: 'model' },
  { ms: video, name: 'Reading, drawing and encoding video', kind: 'video' },
  { ms: tracking, name: 'Following items between frames', kind: 'track' },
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
        <h2>One mistake is not a mistake rate</h2>
        <p>I aimed for at most {percent(study.target)} in the wrong material. Half the photos chose the {percent(study.chosen)} line
          and the other half tested it, with shots from the same ten minutes kept on the same side. The test
          gave {at.wrong} wrong in {at.correct + at.wrong}. The true rate could plausibly be
          anywhere from {(at.ci[0] * 100).toFixed(0)} to {(at.ci[1] * 100).toFixed(1)}%.</p>
        <p>The model's own scores needed fixing first. They were {(study.calibrationError.raw * 100).toFixed(0)} points
          away from how often it was really right, and {(study.calibrationError.calibrated * 100).toFixed(0)} after calibration.</p>
        <p>Most of this waste is plastic, which flatters any average. So here is each material:</p>
        <table>
          <thead><tr><th>Material</th><th>Items</th><th>Noticed</th><th>Sorted alone</th></tr></thead>
          <tbody>{study.materials.map((m) => (
            <tr key={m.name}><th scope="row">{m.name}</th><td>{m.labelled}</td>
              <td>{percent(m.detected / m.labelled)}</td><td>{percent(m.routed / m.labelled)}</td></tr>))}</tbody>
        </table>
        <p className="small">It also acted on {at.unlabelled} boxes that match no label. Some are mistakes, and others are
          real items missing from the dataset's labels.</p>
      </div>
      <RiskCurve />
    </section>
  );
}

export function Timing() {
  return (
    <section className="inside">
      <h2>One frame takes {timing.trackedMs.toFixed(0)} ms on the Jetson. The model is {timing.engineMs.toFixed(0)} of them.</h2>
      <div className="frame" role="img" aria-label={parts.map((p) => `${p.name}, about ${p.ms.toFixed(0)} milliseconds`).join('. ')}>
        {parts.map((p) => <div key={p.kind} className={p.kind} style={{ flexGrow: p.ms }}><b>{p.ms.toFixed(0)} ms</b><span>{p.name}</span></div>)}
      </div>
      <div className="pair">
        <p>Nearly all of the tracking time, {timing.gmcMs.toFixed(0)} ms, went on correcting for a moving camera. A camera
          bolted over a belt doesn't move. Turning that off cut the tracker from {timing.trackerMs.toFixed(0)} ms
          to {timing.trackerNoGmcMs.toFixed(0)}, and every item in my belt clip kept the ID it had before. One clip isn't enough
          to make it the default.</p>
        <p className="small">Jetson Orin Nano at 15 W, TensorRT FP16, about {timing.trackedFps.toFixed(0)} frames a second in full. The three
          parts come from separate runs, one each, so the split is approximate.</p>
      </div>
    </section>
  );
}

export function End() {
  return (
    <section className="inside pair end">
      <div>
        <h2>What I haven't shown</h2>
        <p>Nothing is physically sorted: it makes suggestions, and no machine is attached. It has run on
          recorded video, not a live camera. The wall above uses single photos, while the Jetson watches an
          item for several frames, and I don't have labelled video to score that yet.</p>
        <p>Labelling a longer clip item by item comes next. Then a smaller INT8 model, judged on
          wrong materials as well as speed.</p>
      </div>
      <div>
        <h2>Read the code</h2>
        <ul>{code.map(([text, path]) => <li key={path}><a href={FILES + path}>{text}</a></li>)}</ul>
        <p className="small">Five of us trained the detector, a YOLO26m, at university. The Jetson work, the tracking and
          decisions, the measurements and this page are mine. Belt
          video by <a href="https://www.pexels.com/video/people-working-in-sorting-plastic-bottles-13662401/">Peter Hanzo</a>,
          item photos from <a href="https://github.com/AIRI-Institute/WaRP">WaRP</a>. Code under AGPL-3.0.</p>
      </div>
    </section>
  );
}
