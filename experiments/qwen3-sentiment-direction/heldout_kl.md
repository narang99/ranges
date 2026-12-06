# Held-out KL of each gate (Qwen3-0.6B-Base, every layer)

| corpus | arm | KL / position | loss change (nats) | replaced share: MLP | replaced share: attention |
| --- | --- | ---: | ---: | ---: | ---: |
| wikitext validation | p5/p95 both | 4.8390 | +4.6990 | 0.902 | 0.838 |
| wikitext validation | learned mlp only | 0.5181 | +0.4541 | 0.884 | nan |
| wikitext validation | learned attention only | 0.5995 | +0.5147 | nan | 0.866 |
| wikitext validation | learned both | 0.9410 | +0.8148 | 0.900 | 0.888 |
| imdb test | p5/p95 both | 4.6198 | +4.5974 | 0.901 | 0.817 |
| imdb test | learned mlp only | 0.4761 | +0.4810 | 0.885 | nan |
| imdb test | learned attention only | 0.6093 | +0.5626 | nan | 0.862 |
| imdb test | learned both | 0.9903 | +0.9759 | 0.898 | 0.882 |
