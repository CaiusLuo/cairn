import type { WebCard } from "./data";
import { Icon } from "./Icon";

// URLs come from the server's bounded projection, but render them as plain
// links only: page text is untrusted reference material, never markup.
export function WebSources({ card }: { card: WebCard }) {
  return <section className="wb-sources" aria-label="网页检索来源">
    <h3><Icon name="search" size={15}/>网页检索来源</h3>
    <ul role="list">{card.sources.map(source => <li key={source.url}>
      <div>
        <a href={source.url} target="_blank" rel="noreferrer noopener"><strong>{source.title}</strong></a>
        {source.snippet && <small>{source.snippet}</small>}
      </div>
    </li>)}</ul>
  </section>;
}
