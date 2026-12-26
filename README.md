55.5 on the five practice cities, passing all three service tests in each.  
I start from a spanning tree and try six seeded searches for short networks, penalising indirect trips, vulnerable branches and sparse coverage. I bend the lines towards homes, add short spurs in order of extra people served per kilometre, then trim the best layout while preserving access.  
The biggest saving came from scaling the backbone targets to population and searching longer, cutting 106.7 km across the five practice cities in that revision.  
I expect trouble where a compact centre has a very direct railway but many remote population peaks sit nowhere near a station. I connect every peak, so I may spend too much track reaching those outliers.

## Threadline

[Python source](entry.py) · [Official scoring kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa)

Run with Python 3.12, NumPy 2.2.6 and SciPy 1.15.3. The executable reads just the supplied people and peaks arrays. It expects no city names, stored solutions or network connection.

```sh
python entry.py city.json network.json
```

To reproduce the score, install the kit's requirements and run `python score.py --run /path/to/entry.py` from its root. Copying just the solver and one stripped input to a temporary directory produced byte-identical networks on a second run of all five cases using two logical processors on Windows. Each took 56–74 seconds in that check.

| Practice city | Track (km) | Score | Residents near track | Mean detour | Track at risk |
|---|---:|---:|---:|---:|---:|
| Berlin | 331.4 | 35.9 | 69.21% | 1.3871 | 1.24% |
| Madrid | 398.9 | 56.2 | 74.51% | 1.4044 | 0.99% |
| Seoul | 529.6 | 48.1 | 74.18% | 1.4084 | 1.22% |
| Vienna | 325.1 | 53.4 | 68.48% | 1.4893 | 12.95% |
| Warsaw | 352.3 | 83.7 | 65.18% | 1.4725 | 15.56% |

The overall score averages five length ratios with equal weight. The change described above took total track from 2,196.1 to 2,089.4 km. Further revisions brought the total to 1,937.3 km.

Nine more cities built with the kit passed the three service tests. These were development checks. The five final cities are unknown. This exercise omits topography, construction cost, timetables and other constraints of building real railways.

Practice inputs from the kit use WorldPop 2020 (CC BY 4.0) and railway data © OpenStreetMap contributors (ODbL).
