import data from './data/samples.json';

const sample = data.samples.find((s) => s.id === 'failure')!;

export function Frames() {
  return (
    <section>
      <h2>The bottle that got two answers</h2>
      <div>
        <div className="frames">
          <div>
            <p>To sort a moving item once, the system has to recognise it from one frame to the next. I
              went through this nine-second clip by eye to check, and found a bottle it handled twice.</p>
            <p>At 1.6 seconds it lost sight of the large bottle and asked for a person. Six seconds later
              it gave the same bottle a second ID and suggested the plastic lane. Each decision looks
              reasonable alone. Together they mean one bottle, two instructions.</p>
            <p>I tried holding back a suggestion when a new ID overlaps an old one of the same type. That
              caught this case, but it could also merge two real bottles lying side by side. I haven't
              measured how often, so it's off by default.</p>
          </div>
          <figure>
            <div className="photo crop">
              <svg viewBox="120 300 600 480" role="img" aria-label="One bottle with two overlapping boxes, ID 1 and ID 7">
                <image href={`/${sample.image}`} width={720} height={1280} />
                {sample.objects.map((o) => {
                  const [x1, y1, x2, y2] = o.bbox_xyxy;
                  const second = o.track_id === 7;
                  return (
                    <g key={o.track_id} className={second ? 'focus' : 'ask'}>
                      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} />
                      <text x={x1 + 4} y={second ? y2 + 32 : y1 - 10}>ID {o.track_id}</text>
                    </g>
                  );
                })}
              </svg>
            </div>
            <figcaption>Frame {sample.frame_id}, the moment the second ID appears.</figcaption>
          </figure>
        </div>
      </div>
    </section>
  );
}
