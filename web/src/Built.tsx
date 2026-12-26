const REPO = 'https://github.com/Victor-Johnson/edge-waste-sorter-orin/blob/main/';
const steps = [
  ['Start from the team model', 'A YOLO26m detector trained on 28 kinds of packaging. This part was a five-person university project.', null, ''],
  ['Export it without breaking it', 'PyTorch to ONNX to a TensorRT FP16 engine, with accuracy checked on the same 522 photos. mAP50-95 was 0.462 on the desktop and 0.470 on the Jetson, using different evaluator versions.', 'host/export/export_onnx.py', 'Export code'],
  ['Follow items between frames', 'BoT-SORT tracking, profiled step by step to find what was slow.', 'configs/trackers/botsort_no_gmc.yaml', 'Tracker settings'],
  ['Decide, or ask', 'A small policy waits for several matching looks before it commits, and gives a reason when it asks for a person.', 'edge/pipeline/policy.py', 'Decision policy'],
  ['Refuse the wrong files', 'The Jetson app checks hashes of the model, class list and settings, and will not start if they do not match.', 'edge/pipeline/manifest.py', 'Startup checks'],
  ['Measure the risk', 'Calibration, a held-out test split by capture time, and intervals. The protocol was committed before I ran it.', 'configs/risk_study.yaml', 'Study protocol'],
] as const;

export function Built() {
  return (
    <section>
      <h2>How it's built</h2>
      <div>
        <ol className="steps">
          {steps.map(([title, text, path, link]) => (
            <li key={title}><h3>{title}</h3>
              <p>{text}{path && <> <a href={REPO + path}>{link}</a></>}</p></li>
          ))}
        </ol>
      </div>
    </section>
  );
}
