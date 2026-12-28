import study from './data/study.json';
import timing from './data/timing.json';
import { RiskCurve } from './RiskCurve';

const FILES = 'https://github.com/Victor-Johnson/edge-waste-sorter-orin/blob/main/';
const percent = (v: number) => `${Math.round(v * 100)}%`;
const video = timing.videoMs - timing.engineMs, tracking = timing.trackedMs - timing.videoMs;
const parts = [
  { ms: timing.engineMs, name: 'Recognising the waste', kind: 'model' },
  { ms: video, name: 'Reading and saving the video', kind: 'video' },
  { ms: tracking, name: 'Following each item as it moves', kind: 'track' },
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
        <p>Partly. My aim was no more than {study.target * 100} wrong in every 100, and it beat that. But this was one test, and
          luck plays a part. With different photos it could plausibly be anywhere from none
          to about {(at.ci[1] * 100).toFixed(0)} in every 100.</p>
        <p>Most of this waste is plastic, so one overall score would hide how it does on everything else. Here is
          each material on its own. Cartons and metal are the weak spots, because it often fails to spot them.</p>
        <table>
          <thead><tr><th>Material</th><th>Items</th><th>Noticed</th><th>Sorted by itself</th></tr></thead>
          <tbody>{study.materials.map((m) => (
            <tr key={m.name}><th scope="row">{m.name}</th><td>{m.labelled}</td>
              <td>{percent(m.detected / m.labelled)}</td><td>{percent(m.routed / m.labelled)}</td></tr>))}</tbody>
        </table>
        <p>It also wanted to sort {at.unlabelled} things that aren't on the list of right answers. Some are mistakes. Others are real
          items the list left out.</p>
        <details>
          <summary>For engineers: how I measured this</summary>
          <p className="small">Half the photos chose the {percent(study.chosen)} threshold and the other {study.images.heldout} tested it, with photos from the
            same ten minutes kept on the same side. The 95% bootstrap interval is {(at.ci[0] * 100).toFixed(0)} to {(at.ci[1] * 100).toFixed(1)}%, and one
            error is too few to pin a rate down. Raw model scores had a calibration error
            of {study.calibrationError.raw.toFixed(2)}. Logistic calibration brought it to {study.calibrationError.calibrated.toFixed(2)}.</p>
        </details>
      </div>
      <RiskCurve />
    </section>
  );
}

export function Timing() {
  return (
    <section className="inside">
      <h2>Recognising the waste is the quick part</h2>
      <p>The AI runs on a Jetson Orin Nano, a computer small enough to sit beside a recycling belt. It gets
        through about {timing.trackedFps.toFixed(0)} pictures a second. Each one takes {timing.trackedMs.toFixed(0)} thousandths of a second (ms), and this is where they go:</p>
      <div className="frame" role="img" aria-label={parts.map((p) => `${p.name}, about ${p.ms.toFixed(0)} milliseconds`).join('. ')}>
        {parts.map((p) => <div key={p.kind} className={p.kind} style={{ flexGrow: p.ms }}><b>{p.ms.toFixed(0)} ms</b><span>{p.name}</span></div>)}
      </div>
      <div className="pair">
        <p>Most of the time spent following items went on allowing for a camera that moves. A camera fixed above a
          belt doesn't, so I tried turning that off. That step dropped from {timing.trackerMs.toFixed(0)} ms
          to {timing.trackerNoGmcMs.toFixed(0)}, and it still followed every item in my video the same way. I'd want to see that on
          more than one video before relying on it.</p>
        <details>
          <summary>For engineers: the setup</summary>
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
        <p>It doesn't move anything. It only says where an item should go, and no machine is attached. It has
          worked on recorded video, never a live camera.</p>
        <p>The wall of photos tests one picture of each item. On a belt, the AI gets several looks at an item before
          deciding, and I haven't measured how often that goes wrong. That's next, and it
          means labelling a longer video by hand. After that I'll try a smaller, faster version of the AI.</p>
      </div>
      <div>
        <h2>For engineers: the code</h2>
        <ul>{code.map(([text, path]) => <li key={path}><a href={FILES + path}>{text}</a></li>)}</ul>
        <p className="small">Five of us trained the AI at university. Getting it onto the small computer, following items,
          deciding when to ask, the measurements and this page are my work. Belt
          video by <a href="https://www.pexels.com/video/people-working-in-sorting-plastic-bottles-13662401/">Peter Hanzo</a>,
          item photos from <a href="https://github.com/AIRI-Institute/WaRP">WaRP</a>. Code under AGPL-3.0.</p>
      </div>
    </section>
  );
}
