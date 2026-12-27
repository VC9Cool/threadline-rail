54.9 on the five practice cities. All five pass the three service tests.  
I start with a spanning tree and run six seeded searches for routes that keep journeys direct and limit the damage from a broken link. I bend the lines towards dense neighbourhoods, then use integer programming to choose short branches that preserve access to homes.  
The largest saving came from adjusting the main routes to the population pattern and searching longer, which saved 106.7 km across the practice cities in one revision.  
I expect trouble where a short railway serves a dense centre and outlying peaks have few passengers. Connecting every peak can use more track than the real network.

## Threadline

[Python source](entry.py) · [Scoring kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa)

Run with Python 3.12, NumPy 2.2.6 and SciPy 1.15.3. The solver reads only the people and peaks arrays supplied by the kit. Each city uses the same rules and seeds.

```sh
python entry.py city.json network.json
```

To reproduce the practice score, install the kit's requirements and run `python score.py --run /path/to/entry.py` from the kit directory. A lower score means less track relative to the real railway, provided the design beats it on all three service tests. A failed test gives the city a score of 150.

| Practice city | Track (km) | Score | Residents near track | Mean detour | Track at risk |
|---|---:|---:|---:|---:|---:|
| Berlin | 328.9 | 35.7 | 69.21% | 1.3871 | 1.25% |
| Madrid | 393.6 | 55.4 | 74.52% | 1.4044 | 1.01% |
| Seoul | 514.5 | 46.7 | 74.18% | 1.4084 | 1.26% |
| Vienna | 324.5 | 53.3 | 68.49% | 1.4893 | 12.97% |
| Warsaw | 351.7 | 83.5 | 65.18% | 1.4725 | 15.59% |

The largest change reduced track from 2,196.1 to 2,089.4 km. Later versions brought the total to 1,937.3 km, then 1,913.2 km. The overall score gives each city equal weight.

Two runs of the kit on Windows with two logical processors produced byte-identical networks for all five cities, along with identical score and preview files. Each city took 126 to 156 seconds. I have not tested the organiser's Linux setup.

## Where this approach falls short

I used 24 more cities with 3 to 13 million residents as development data. The revised solver passed the three service tests in all 24, up from 18. The mean score fell from 91.4 to 68.9. I used these results to tune the solver, so the five unseen cities remain the real test.

In Philadelphia, Sydney and Toronto the solver spent extra track on coverage and scored worse. In Rio de Janeiro it passed all three service tests but used so much track that the score still reached the cap of 150.

This exercise omits terrain, timetables, construction costs and other practical constraints. Practice data comes from WorldPop 2020 (CC BY 4.0) and © OpenStreetMap contributors (ODbL).
