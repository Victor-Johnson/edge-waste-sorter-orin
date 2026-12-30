import data from './data/compare.json';
import study from './data/study.json';

type Bar = { name: string; value: number; label?: string; best?: boolean };
const { max_class_score: raw, material_sum: added, calibrated } = data.rules;
const { fps, model } = data;

function Bars({ title, unit, bars, children }: { title: string; unit: string; bars: Bar[]; children: React.ReactNode }) {
  const most = Math.max(...bars.map((b) => b.value));
  return (
    <div>
      <h3>{title}</h3>
      <p className="small">{unit}</p>
      <dl className="bars">{bars.map((b) => [
        <dt key={b.name} className={b.best ? 'best' : ''}>{b.name}</dt>,
        <dd key={`${b.name} value`} className={b.best ? 'best' : ''}>
          <i style={{ width: `${(b.value / most) * 100}%` }} />{b.label ?? b.value}</dd>,
      ])}</dl>
      <p>{children}</p>
    </div>
  );
}

export function Compare() {
  return (
    <section className="inside compare">
      <h2>What I tried, and what it changed</h2>
      <p>Each chart changes one thing and keeps the rest the same. The black bar is the best result.</p>
      <div className="rows">
        <Bars title="Making its confidence honest" unit="Gap between how sure it was and how often it was right, in points. Lower is better."
          bars={[{ name: 'Raw score', value: raw.gap }, { name: 'Added by material', value: added.gap },
            { name: 'Calibrated', value: calibrated.gap, best: true }]}>
          The raw score is the model's own number. Adding by material combines its scores for, say, every kind of plastic.
          Calibration corrects the number using past results, and made the biggest difference. When the model says 90% now, it means something close to 90%.
        </Bars>
        <Bars title="Sorting more without a person" unit={`Items sorted by itself, out of ${study.labelled}. Higher is better.`}
          bars={[{ name: 'Raw score', value: raw.sorted }, { name: 'Added by material', value: added.sorted },
            { name: 'Calibrated', value: calibrated.sorted, best: true }]}>
          All three aimed for the same {study.target * 100}% error limit, and got {raw.wrong}, {added.wrong} and {calibrated.wrong} wrong.
          Adding up the scores for each material did worse, because it had to be set much stricter to stay under that limit. Calibration
          sorted {calibrated.sorted - raw.sorted} more items than the raw score, a small gain that could partly be luck.
        </Bars>
        <Bars title="Following items faster" unit="Video frames per second on the Jetson. Higher is better."
          bars={[{ name: 'Default tracker', value: fps.default, label: fps.default.toFixed(1) },
            { name: 'No camera-motion correction', value: fps.noMotion, label: fps.noMotion.toFixed(1), best: true }]}>
          That is {Math.round((fps.noMotion / fps.default - 1) * 100)}% faster, from one run of each on the same video. It isn't the default
          yet, because I want to test it on more videos.
        </Bars>
        <Bars title="Shrinking the model for your browser" unit="Download size in MB. Lower is better."
          bars={[{ name: 'Full precision (FP32)', value: model.full.mb }, { name: 'Half precision (FP16)', value: model.half.mb, best: true }]}>
          Storing each number in half the space halved the download. Accuracy (mAP50-95, a standard detection score
          out of 1) {model.full.map.toFixed(3) === model.half.map.toFixed(3) ? `stayed at ${model.half.map.toFixed(3)}`
            : `went from ${model.full.map.toFixed(3)} to ${model.half.map.toFixed(3)}, which is no real change`}.
        </Bars>
      </div>
    </section>
  );
}
