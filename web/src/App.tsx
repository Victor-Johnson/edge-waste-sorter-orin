import { Built } from './Built';
import { Frames } from './Frames';
import { Replay } from './Replay';
import { RiskStudy } from './RiskStudy';
import { Timing } from './Timing';
import { TryIt } from './TryIt';

const REPO = 'https://github.com/Victor-Johnson/edge-waste-sorter-orin';
const showDetector = import.meta.env.VITE_DETECTOR === 'on';

export function App() {
  return (
    <>
      <header>
        <Replay>
          <p className="by"><a href="https://victorjohnson.dev">Victor Johnson</a></p>
          <h1>When should a waste sorter ask for help?</h1>
          <p className="lead">
            I took a waste detector my team trained and got it running on a Jetson Orin Nano, a small
            computer that could sit beside a recycling belt. Then I measured when it's safe to let it
            decide, and when it should hand the item to a person.
          </p>
          <p className="links"><a href="#ask">See the answer</a>
            {showDetector && <a href="#try">Run it yourself</a>}<a href={REPO}>Read the code</a></p>
        </Replay>
      </header>
      <main>
        <RiskStudy />
        <Frames />
        <Timing />
        {showDetector && <TryIt />}
        <Built />
        <section>
          <h2>What this doesn't prove yet</h2>
          <div>
          <ul className="plain">
            <li>Nothing is physically sorted. The system makes suggestions, and no machine is connected.</li>
            <li>The slider uses single photos. The version on the Jetson watches an item for several
              frames first, and I don't have labelled video to score that.</li>
            <li>There are few glass and metal items in the test photos, so those results are rough.</li>
            <li>It has run on recorded video, not a live camera.</li>
          </ul>
          <p>Next I want to label individual items through a longer clip, which would let me measure
            the double counting properly. After that I'd compare a smaller INT8 version of the model
            on both speed and wrong-material rate.</p>
          </div>
        </section>
      </main>
      <footer>
        <p>The detector came out of a five-person university project. The Jetson deployment, tracking,
          decision policy, measurements and this page are my follow-on work.</p>
        <p>Belt footage: <a href="https://www.pexels.com/video/people-working-in-sorting-plastic-bottles-13662401/">Peter
          Hanzo on Pexels</a>. Test photos: the <a href="https://github.com/AIRI-Institute/WaRP">WaRP
          dataset</a>. Every number here comes from a result file in the <a href={REPO}>repository</a>, which is open source under AGPL-3.0.</p>
      </footer>
    </>
  );
}
