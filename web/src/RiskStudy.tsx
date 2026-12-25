import { useMemo, useState } from 'react';
import study from './data/study.json';
import { RiskCurve } from './RiskCurve';

const percent = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
const start = study.curve.findIndex((p) => p.t === study.chosen);

export function RiskStudy() {
  const [index, setIndex] = useState(start);
  const point = study.curve[index];
  const routed = point.correct + point.wrong;
  const review = study.labelled - study.missed - routed;
  const dots = useMemo(() => {
    const kinds: [string, number][] = [['wrong', point.wrong], ['right', point.correct],
      ['review', review], ['missed', study.missed]];
    return kinds.flatMap(([kind, n]) => Array.from({ length: n }, () => kind));
  }, [point, review]);
  const summary = `Sorts ${routed} of ${study.labelled} items itself, ${point.wrong} into the wrong material. `
    + `Asks a person about ${review}. Misses ${study.missed}.`;

  return (
    <section id="ask">
      <h2>It can sort {percent(study.curve[start].coverage)} of items by itself, and rarely gets the material wrong</h2>
      <div>
      <p>
        I tested it on {study.images.heldout} recycling-plant photos containing {study.labelled} labelled
        items. Each dot below is one item. Move the slider to choose how sure the system must be before
        it acts alone.
      </p>
      <figure className="wide">
        <div className="control">
          <label htmlFor="sure">How sure must it be? <strong>{percent(point.t)}</strong></label>
          <input id="sure" type="range" min={0} max={study.curve.length - 1} value={index}
            aria-valuetext={`${percent(point.t)} sure. ${summary}`}
            onChange={(e) => setIndex(Number(e.target.value))} />
          <div className="ends"><span>Act on a hunch</span><span>Ask about nearly everything</span></div>
          <button type="button" onClick={() => setIndex(start)} disabled={index === start}>
            Back to my setting ({percent(study.chosen)})
          </button>
        </div>
        <dl className="key">
          <div><dt><i className="dot right" />Sorted correctly</dt><dd>{point.correct}</dd></div>
          <div><dt><i className="dot wrong" />Wrong material</dt><dd>{point.wrong}</dd></div>
          <div><dt><i className="dot review" />Sent to a person</dt><dd>{review}</dd></div>
          <div><dt><i className="dot missed" />Never noticed</dt><dd>{study.missed}</dd></div>
        </dl>
        <div className="dots" role="img" aria-label={summary}>
          {dots.map((kind, i) => <i key={i} className={`dot ${kind}`} />)}
        </div>
        <figcaption>
          At this setting it also acts on {point.unlabelled} boxes that match no label. At {percent(study.chosen)}, some of
          those are mistakes, and others are real bottles and cartons missing from the dataset's labels.
        </figcaption>
      </figure>

      <h3>How I chose {percent(study.chosen)}</h3>
      <p>
        I set the target first: at most {percent(study.target)} of sorted items in the wrong material. I
        split the photos in two, keeping shots taken within the same ten minutes together, and picked the
        setting on one half. The slider shows the other half. {study.curve[start].wrong === 1
          ? 'One mistake is too few to pin down the true rate, so read the shaded range and not just the line.'
          : 'Read the shaded range and not just the line.'}
      </p>
      <RiskCurve index={index} onPick={setIndex} />

      <h3>What else the test showed</h3>
      <p>
        <strong>The model was more reliable than its scores said.</strong> On average its raw score was
        {' '}{(study.calibrationError.raw * 100).toFixed(0)} points away from how often it was right.
        After calibration the gap was {(study.calibrationError.calibrated * 100).toFixed(0)} points, so
        “{percent(study.chosen)} sure” now means roughly that.
      </p>
      <p>
        <strong>Choosing the wrong material isn't the main weakness.</strong> Missing the item is:
        {' '}{percent(study.missed / study.labelled)} were never noticed at any setting. It is also much
        less willing to commit on anything that isn't plastic. Always guessing “plastic” would be wrong
        {' '}{percent(study.alwaysPlasticWrong)} of the time, so I checked each material separately.
      </p>
      <table>
        <caption>What happens to each material at {percent(study.chosen)} sure</caption>
        <thead><tr><th>Material</th><th>Items</th><th>Noticed</th><th>Sorted alone</th></tr></thead>
        <tbody>
          {study.materials.map((m) => (
            <tr key={m.name}><th scope="row">{m.name}</th><td>{m.labelled}</td>
              <td>{percent(m.detected / m.labelled)}</td><td>{percent(m.routed / m.labelled)}</td></tr>
          ))}
        </tbody>
      </table>
      </div>
    </section>
  );
}
