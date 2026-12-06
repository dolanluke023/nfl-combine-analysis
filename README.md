# Does the NFL Combine Matter?
Luke Dolan

## The Question

Every spring, NFL prospects compete in and complete various drills at
the NFL Combine. Teams spend a lot of time on these numbers and
movements, so I wanted to see how much they really matter for what
happens in the NFL. My main questions are:

1.  How do Combine results differ by position?
2.  Do drafted players test better than undrafted players?
3.  Does draft position or Combine athleticism line up with how much a
    player starts in the NFL?

## The Data

The data comes from the [2027 NFL Big Data
Bowl](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) on
Kaggle. I used three of the smaller files, which are saved in the `data`
folder of this repository:

- `players.csv`: one row per player with name, position, birth date,
  college, and draft info
- `combine_results.csv`: each player’s Combine measurements and drill
  results
- `player_career_successes.csv`: career games, starts, snaps, and honors

All three files cover the same 510 players from the 2023, 2024, and 2025
draft classes.

## Read

Below, I load pandas, seaborn, and matplotlib, then read in the three
files and check their shapes.

``` python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

players = pd.read_csv("data/players.csv")
combine = pd.read_csv("data/combine_results.csv")
careers = pd.read_csv("data/player_career_successes.csv")

print(players.shape)
print(combine.shape)
print(careers.shape)
```

    (510, 10)
    (510, 18)
    (510, 9)

``` python
players.head()
```

       nfl_id     display_name  draft_year nfl_position  birth_date  college_name       college_conference  draft_round  draft_pick_within_round  draft_overall_pick
    0   55867    Will Anderson        2023           DE  2001-09-02       Alabama  Southeastern Conference          1.0                      3.0                 3.0
    1   55870    Paris Johnson        2023            T  2001-07-31    Ohio State       Big Ten Conference          1.0                      6.0                 6.0
    2   55874   Darnell Wright        2023            T  2001-08-10     Tennessee  Southeastern Conference          1.0                     10.0                10.0
    3   55875  Peter Skoronski        2023            G  2001-07-31  Northwestern       Big Ten Conference          1.0                     11.0                11.0
    4   55877   Lukas Van Ness        2023           DE  2001-07-06          Iowa       Big Ten Conference          1.0                     13.0                13.0

``` python
combine.head()
```

       draft_year  nfl_id combine_position  combine_height  combine_weight  hand_size  arm_length  wing_span  ten_yd_split  forty  vertical  broad_jump  three_cone  short_shuttle  bench_reps  \
    0        2023   56040               TE          77.875             245     10.000      32.250     79.750          1.60   4.84      38.5       125.0         NaN            NaN         NaN   
    1        2023   56010               DB          70.625             191      8.750      29.625     72.250          1.58   4.59      33.5       116.0         NaN            NaN        23.0   
    2        2023   56085               TE          79.375             255     10.250      34.000     83.125          1.57   4.55      40.0       128.0        6.87           4.12        23.0   
    3        2023   56056               WR          72.250             192      9.625      31.875     76.125          1.51   4.33       NaN         NaN         NaN            NaN         NaN   
    4        2023   56118               WR          71.625             191      9.500      31.000     75.000          1.52   4.54      38.5       120.0        6.98           4.15        14.0   

       ngs_athleticism_score  ngs_college_production_score  ngs_final_score  
    0                     60                           NaN              NaN  
    1                     60                          77.0             74.0  
    2                     97                          65.0             79.0  
    3                     76                          68.0             73.0  
    4                     65                          65.0             64.0  

``` python
careers.head()
```

       nfl_id  career_offensive_snaps  career_defensive_snaps  career_special_teams_snaps  career_games_active  career_games_started  ap_all_pro_1st_team  ap_all_pro_2nd_team  pro_bowl_original_ballot
    0   55867                       0                    1884                          92                   51                    44                    1                    0                         1
    1   55870                    2802                       0                         169                   47                    43                    0                    0                         0
    2   55874                    3222                       0                         167                   51                    49                    0                    1                         0
    3   55875                    3011                       0                         170                   51                    48                    0                    0                         0
    4   55877                       0                    1056                         387                   51                     2                    0                    0                         0

All three files have an `nfl_id` column, which is the key I’ll merge on.

## Merge

I’m using left joins with `players` as my focal data, then merging the
Combine and career data into it. `players` and `combine` share both
`nfl_id` and `draft_year`, so I merge on both to avoid a duplicate
`draft_year` column.

``` python
nfl = pd.merge(
  left = players,
  right = combine,
  on = ["nfl_id", "draft_year"],
  how = "left"
)

nfl = pd.merge(
  left = nfl,
  right = careers,
  on = "nfl_id",
  how = "left"
)

nfl.shape
```

    (510, 34)

There are still 510 rows after merging, so no player got duplicated.

## Clean and Create New Variables

### Missing values

Checking which columns have missing values:

``` python
nfl.isna().sum()[nfl.isna().sum() > 0]
```

    draft_round                     127
    draft_pick_within_round         127
    draft_overall_pick              127
    ten_yd_split                     85
    forty                            86
    vertical                         72
    broad_jump                       87
    three_cone                      330
    short_shuttle                   309
    bench_reps                      318
    ngs_college_production_score      1
    ngs_final_score                   1
    dtype: int64

Two kinds of missing values show up:

- **Draft columns:** 127 players have no draft round because they went
  undrafted. That’s real information, not bad data, so I make a
  `drafted` column instead of dropping them.
- **Drill columns:** a lot of players skip some drills (especially the
  three cone, short shuttle, and bench). I leave those as missing, since
  pandas skips missing values when it calculates means.

``` python
nfl["drafted"] = nfl["draft_round"].notna()

nfl["draft_status"] = "Undrafted"
nfl.loc[nfl["drafted"], "draft_status"] = "Drafted"

nfl["draft_status"].value_counts()
```

    draft_status
    Drafted      383
    Undrafted    127
    Name: count, dtype: int64

### Dates: age at the draft

`birth_date` is read in as text, so I convert it with
`pd.to_datetime()`. Then I calculate each player’s age in the year they
were drafted.

``` python
nfl["birth_date"] = pd.to_datetime(nfl["birth_date"])

nfl["age_at_draft"] = nfl["draft_year"] - nfl["birth_date"].dt.year

nfl["age_at_draft"].describe().round(1)
```

    count    510.0
    mean      23.1
    std        1.1
    min       21.0
    25%       22.0
    50%       23.0
    75%       24.0
    max       27.0
    Name: age_at_draft, dtype: float64

### Strings: cleaning up conference names

Every conference name ends in “Conference” (for example, “Southeastern
Conference”), so I remove that word to make the tables easier to read.

``` python
nfl["conference"] = nfl["college_conference"].str.replace(" Conference", "")

nfl["conference"].value_counts().head(8)
```

    conference
    Southeastern         142
    Big Ten               96
    Atlantic Coast        81
    Big Twelve            71
    Pacific Twelve        44
    Independent           14
    American Athletic     14
    Mountain West         10
    Name: count, dtype: int64

The SEC sent the most players by a wide margin, followed by the Big Ten
and the ACC.

### Starts per season

A player from the 2023 class has had three seasons to start games, while
a 2025 rookie has only had one. To compare them fairly, I divide career
starts by the number of seasons each player has had (2026 minus their
draft year).

``` python
nfl["seasons"] = 2026 - nfl["draft_year"]

nfl["starts_per_season"] = nfl["career_games_started"] / nfl["seasons"]

nfl[["display_name", "draft_year", "career_games_started", "starts_per_season"]].head()
```

          display_name  draft_year  career_games_started  starts_per_season
    0    Will Anderson        2023                    44          14.666667
    1    Paris Johnson        2023                    43          14.333333
    2   Darnell Wright        2023                    49          16.333333
    3  Peter Skoronski        2023                    48          16.000000
    4   Lukas Van Ness        2023                     2           0.666667

## Subset

Who ran the fastest 40-yard dash? `idxmax()` and `idxmin()` give the row
of the highest and lowest value, and since a lower 40 time is faster, I
use `idxmin()`.

``` python
nfl.loc[nfl["forty"].idxmin(), ["display_name", "nfl_position", "forty", "draft_round"]]
```

    display_name    Maxwell Hairston
    nfl_position                  CB
    forty                       4.28
    draft_round                  1.0
    Name: 346, dtype: object

Which players were both elite athletes (NGS athleticism score of 85 or
higher) and full-time starters (13+ starts per season)?

``` python
nfl.query("ngs_athleticism_score >= 85 and starts_per_season >= 13")[
  ["display_name", "nfl_position", "ngs_athleticism_score", "draft_overall_pick", "starts_per_season"]
]
```

             display_name nfl_position  ngs_athleticism_score  draft_overall_pick  starts_per_season
    165      Byron Murphy           DT                     87                16.0               13.0
    169  Quinyon Mitchell           CB                     87                22.0               16.0
    170      Brian Thomas           WR                     93                23.0               15.0
    201      Cooper Beebe            C                     93                73.0               13.5
    230   Mason McCormick            G                     86               119.0               15.5
    337     Will Campbell            T                     86                 4.0               13.0
    338     Armand Membou            T                     89                 7.0               17.0
    341        Grey Zabel            G                     85                18.0               17.0
    359     Tate Ratledge            G                     99                57.0               17.0
    380      Jared Wilson            G                     97                95.0               13.0

## Summarize

### Combine results by position

Below, I group by Combine position and use `.agg()` to get the average
height, weight, 40 time, and athleticism score for each group, plus a
count of players.

``` python
position_summary = (
  nfl
  .groupby("combine_position", as_index = False)
  .agg(players = ("nfl_id", "count"),
       avg_height = ("combine_height", "mean"),
       avg_weight = ("combine_weight", "mean"),
       avg_forty = ("forty", "mean"),
       avg_athleticism = ("ngs_athleticism_score", "mean"))
  .sort_values("avg_forty")
  .round(2)
)

position_summary
```

      combine_position  players  avg_height  avg_weight  avg_forty  avg_athleticism
    4               WR      107       72.78      197.17       4.47            73.68
    0               DB      122       72.08      195.27       4.49            69.88
    3               TE       42       76.81      249.40       4.70            71.52
    1               DL      118       75.54      281.59       4.86            71.04
    2               OL      121       76.98      314.47       5.15            75.67

As you’d expect, defensive backs and wide receivers are the fastest, and
offensive linemen are the heaviest and slowest.

### Drafted vs. undrafted

``` python
nfl.groupby("draft_status")[["forty", "vertical", "broad_jump", "ngs_athleticism_score", "starts_per_season"]].mean().round(2)
```

                  forty  vertical  broad_jump  ngs_athleticism_score  starts_per_season
    draft_status                                                                       
    Drafted        4.71     34.41      119.11                  74.51               5.01
    Undrafted      4.82     32.05      115.26                  66.24               0.38

Drafted players ran faster, jumped higher and farther, and had higher
athleticism scores. They also started far more games per season.

### Starts by draft round

``` python
nfl.groupby("draft_round")["starts_per_season"].agg(["count", "mean"]).round(2)
```

                 count   mean
    draft_round              
    1.0             38  12.22
    2.0             59   9.18
    3.0             59   5.74
    4.0             59   4.62
    5.0             62   2.66
    6.0             50   1.73
    7.0             56   0.90

Starts per season drop steadily with each round. First-rounders start
about 12 games a season, while seventh-rounders start less than one.

## Reshape

### Melting the drills to long format

The drill results are in wide format, with one column per drill. Melting
them into one `drill` column and one `result` column lets me summarize
every drill at once with a single `groupby`.

``` python
drills = nfl.melt(
  id_vars = ["nfl_id", "combine_position"],
  value_vars = ["forty", "ten_yd_split", "vertical", "broad_jump", "bench_reps"],
  var_name = "drill",
  value_name = "result"
)

drills.head()
```

       nfl_id combine_position  drill  result
    0   55867               DL  forty    4.60
    1   55870               OL  forty     NaN
    2   55874               OL  forty    5.01
    3   55875               OL  forty    5.16
    4   55877               DL  forty    4.58

``` python
drills.groupby("drill")["result"].agg(["count", "mean", "min", "max"]).round(2)
```

                  count    mean    min     max
    drill                                     
    bench_reps      192   21.72   8.00   39.00
    broad_jump      423  118.15  93.00  138.00
    forty           424    4.73   4.28    5.48
    ten_yd_split    425    1.63   1.46    1.96
    vertical        438   33.81  23.00   44.00

The count column shows how many players skipped drills. The 40 was run
by 424 of the 510 players, but bench press was done by fewer than 200.

### Pivot table: draft round by position

`pivot_table()` counts how many players at each position went in each
round.

``` python
round_by_position = nfl.pivot_table(
  index = "draft_round",
  columns = "combine_position",
  values = "nfl_id",
  aggfunc = "count"
)

round_by_position
```

    combine_position    DB    DL    OL   TE    WR
    draft_round                                  
    1.0                5.0   9.0  17.0  NaN   7.0
    2.0               13.0  14.0  17.0  4.0  11.0
    3.0               16.0  13.0  12.0  4.0  14.0
    4.0               12.0  17.0  11.0  6.0  13.0
    5.0               23.0  14.0  11.0  8.0   6.0
    6.0               13.0  12.0  10.0  2.0  13.0
    7.0               15.0  10.0  11.0  7.0  13.0

## Iteration

To see which Combine numbers relate most to NFL starts, I loop over each
measurement and store its correlation with starts per season. Following
what we did in class, I pre-allocate the results data frame first and
then fill it in.

``` python
measures = ["forty", "ten_yd_split", "vertical", "broad_jump", "bench_reps",
            "combine_weight", "ngs_athleticism_score", "ngs_final_score", "draft_overall_pick"]

corr_results = pd.DataFrame({
  "measure": measures,
  "correlation": [None] * len(measures)
})

for measure in measures:
  corr = nfl[measure].corr(nfl["starts_per_season"])
  corr_results.loc[corr_results["measure"] == measure, "correlation"] = round(corr, 3)

corr_results.sort_values("correlation")
```

                     measure correlation
    8     draft_overall_pick      -0.629
    3             broad_jump      -0.046
    2               vertical       0.024
    0                  forty       0.028
    1           ten_yd_split       0.036
    5         combine_weight       0.126
    4             bench_reps       0.133
    6  ngs_athleticism_score       0.253
    7        ngs_final_score       0.563

Draft pick has the strongest relationship by far: the later a player is
picked, the fewer games he starts. NGS final score, which blends
athleticism with college production, comes next. The individual drills
have only weak relationships with starting.

## Visualize

### 1. 40-yard dash times by position

Same approach as Homework 2: `.hist()` with `by` gives each position its
own panel.

``` python
nfl.hist(
  column = "forty", by = "combine_position", bins = 15,
  figsize = (12, 8), sharex = True
)
plt.show()
```

![](README_files/figure-commonmark/cell-22-output-1.png)

Each position group has its own speed range. Defensive backs and
receivers are mostly in the 4.3s and 4.4s, while offensive linemen are
mostly in the 5s.

### 2. Weight vs. 40 time, colored by position

``` python
plt.figure(figsize = (10, 6))

sns.scatterplot(data = nfl, x = "combine_weight", y = "forty",
                hue = "combine_position", s = 60)

plt.title("Combine Weight vs. 40-Yard Dash Time by Position")
plt.xlabel("Weight (lbs)")
plt.ylabel("40-Yard Dash (seconds)")
plt.legend(title = "Position", bbox_to_anchor = (1.02, 1), loc = "upper left")

plt.show()
```

![](README_files/figure-commonmark/cell-23-output-1.png)

Heavier players run slower, and the positions form clear clusters. It
also shows which players are unusually fast for their size, like the
defensive linemen who sit lower than the rest of their group.

### 3. Draft pick vs. starts per season

``` python
nfl.plot.scatter(x = "draft_overall_pick", y = "starts_per_season", alpha = 0.4,
                 title = "Draft Pick vs. Starts per Season")
plt.xlabel("Overall Draft Pick")
plt.ylabel("Starts per Season")
plt.show()
```

![](README_files/figure-commonmark/cell-24-output-1.png)

Early picks are spread across the top of the chart, and starts thin out
as picks get later. There are still some late-round picks who became
regular starters.

### 4. Athleticism score vs. starts per season

``` python
sns.regplot(data = nfl, x = "ngs_athleticism_score", y = "starts_per_season")

plt.title("NGS Athleticism Score vs. Starts per Season")
plt.xlabel("NGS Athleticism Score")
plt.ylabel("Starts per Season")
plt.show()
```

![](README_files/figure-commonmark/cell-25-output-1.png)

The trend line slopes up, so more athletic players do start a little
more, but the points are widely scattered. Athleticism by itself doesn’t
predict who becomes a starter.

## Conclusion

- **Position:** Combine results depend heavily on position, so a
  player’s numbers only mean something compared with others at his
  position.
- **Drafted vs. undrafted:** drafted players test better on average in
  every drill, so teams clearly use the Combine.
- **Starting in the NFL:** draft position lines up with starts per
  season much more strongly than any single Combine drill. Athleticism
  helps, but it’s only one part of what makes a starter.

**Limitations:** these draft classes are recent, so careers are short
(only one season for the 2025 class), and many players skipped drills.
With more seasons of data, it would be interesting to see whether the
late-round starters keep it up.
