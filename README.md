53.7 on the five practice cities. All five pass the three service tests.  
I start with a spanning tree, run six seeded searches and bend the routes towards homes. I choose short access branches by integer programming, then let nearby lines share track and move their junctions to shorten the network.  
Adapting the main routes to the population pattern and searching longer saved 106.7 km across the five cities in one revision.  
I expect trouble where the real railway is short and many outlying peaks have few passengers. In Rio de Janeiro the design passed every service test but hit the length cap.

## Threadline

[Python source](entry.py) · [Scoring kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa)

Run with Python 3.12, NumPy 2.2.6, SciPy 1.15.3 and NetworkX 3.4.2. The solver reads only the people and peaks arrays supplied by the kit. Each city uses the same rules and seeds.

```sh
python entry.py city.json network.json
```

To reproduce the practice score, install the kit's requirements and run `python score.py --run /path/to/entry.py` from the kit directory. A lower score means less track relative to the real railway, provided the design beats it on all three service tests. A failed test gives the city a score of 150.

| Practice city | Track (km) | Score | Residents near track | Mean detour | Track at risk |
|---|---:|---:|---:|---:|---:|
| Berlin | 320.4 | 34.7 | 68.63% | 1.3854 | 1.29% |
| Madrid | 384.2 | 54.1 | 73.93% | 1.3994 | 1.05% |
| Seoul | 493.1 | 44.8 | 73.58% | 1.4095 | 1.33% |
| Vienna | 320.2 | 52.6 | 68.32% | 1.4773 | 13.31% |
| Warsaw | 347.6 | 82.5 | 64.79% | 1.4746 | 15.67% |

The largest single saving brought the total from 2,196.1 to 2,089.4 km. Subsequent versions reached 1,913.2 km. This revision cuts another 47.7 km, bringing the total to 1,865.5 km. The score gives each city equal weight.

Two runs of the kit with different Python hash seeds on Windows, restricted to two logical processors, produced identical bytes for all five networks, score.json and preview.png. Each city took 53 to 72 seconds. The organiser will run the final on Linux.

## Testing on other cities

The solver spends less track on extra coverage when a small number of grid cells hold a large share of the population. It also considers moving the point where two routes split. A shorter branch can put homes out of reach, so I checked all three service metrics as well as track length.

I used the kit to compare this revision with the preceding entry. Each group below excludes the five practice cities. These means use the unrounded city scores.

| Group | Cities | Previous | Current | Passed all three tests |
|---|---:|---:|---:|---:|
| Used during development | 36 | 77.60 | 73.88 | 36/36 |
| Built after freezing the code | 4 | 84.49 | 78.73 | 4/4 |

For the last check I chose ten station centres in advance. Four met the population and station requirements. In Hangzhou, Kunming, Suzhou and Zhengzhou the program shortened the network while still passing all three tests. All four are in China, so this is a narrow check of transfer to unseen cities.

Rio de Janeiro illustrates the remaining risk. Its real network measured 166.0 km in the test area. My design used 303.8 km, enough for the maximum score of 150 even though it improved every service measure. Only the organiser's five hidden cities determine the final score.

This exercise omits terrain, timetables, construction costs and other practical constraints. Practice data comes from WorldPop 2020 (CC BY 4.0) and © OpenStreetMap contributors (ODbL).
