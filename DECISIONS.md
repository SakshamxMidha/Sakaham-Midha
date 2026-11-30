# DECISIONS

## 1. The Visit

**S07, Riverbend Farm — Check the wind calibration constant in the logger before making any hardware changes.**

Until 25 March, S07's daily average wind speed was around 1.05 times the median of the other seven stations. However, from 27 March onwards, it dropped to just 0.24 times the median and remained at that level until the end of the observation period. The other seven stations showed no similar change.

Since the station's surroundings and shelter conditions would not change overnight, I believe the problem is more likely related to the instrument. The maintenance log also shows that a new anemometer from a different manufacturer was installed on 26 March using the same connection. The logger may still be using the calibration constant of the previous anemometer, which would explain the incorrect wind readings.

I would first check the calibration constant currently stored in the logger and compare it with the pulse specification of the newly installed anemometer. If they do not match, I would update the logger settings. If they already match, I would then inspect the connection, cable and anemometer cups.

**Why not S04?**

S04 also has an ongoing issue, but it mainly affects daytime temperature readings. Its solution is relatively straightforward and may only require adding shade or repainting the station post. S07 is a higher priority because its entire wind measurement channel is affected, and fixing it requires checking and potentially changing the logger configuration. This is the task that specifically requires a technician. S02 and S06 do not currently require any physical intervention.

## 2. My Least Certain Decision

**Excluding S04's daytime temperature readings from 20 March onwards.**

There are reasons to believe that S04's daytime temperature measurements are affected by solar heating.

After 20 March, S04 records temperatures around 3.1 K higher than the network during bright sunlight compared with nighttime conditions. This difference also increases with solar irradiance, with a relationship of approximately +3.8 K per 1000 W/m² and a correlation coefficient of r = 0.63.

At night, however, its relationship with the other stations remains unchanged. This suggests that the issue could be related to sunlight affecting the temperature sensor rather than a general sensor calibration problem.

There are also some reasons why I am not completely confident about this decision.

First, the issue appears on 20 March, which is five days after the station was painted. The temperature difference gradually increases from around +0.6 K to more than +5 K by 11 April. It is difficult to determine how much of this change is caused by increasing spring sunlight and how much is due to the station itself.

Another concern is that this type of comparison can produce misleading results. For example, S01 is located at an elevation of 2913 m and naturally shows a different temperature relationship with sunlight compared with the lower-altitude stations. Despite this difference, S01 is healthy throughout the observation period.

This is why I would focus on changes in the station's behaviour rather than simply comparing its readings with other stations. Even then, excluding three weeks of data is a significant decision, and I would want additional evidence before making it permanent.

**What would help confirm the decision?**

I would place a fan-aspirated thermometer next to the existing temperature shield and collect readings over a few clear days. Since aspirated sensors continuously draw air across the sensor, they reduce the effect of reflected sunlight.

If both sensors agree at night but show different readings during the day, it would provide stronger evidence that sunlight is affecting S04's measurements. It would also help estimate the actual temperature error, allowing me to correct the readings instead of completely excluding them.

## 3. Where My Initial Approach Was Wrong

### (a) Change-point detection identified the wrong date

In my initial implementation, I used the difference between the medians before and after a possible change point to identify sudden changes in the data.

When I applied this method to S06's logger and GPS time offsets, it identified 16 March as the change point and classified the clock as unfixable.

The output was:

```text
S06,all,2025-03-16 23:00,…,logger clock disagrees with GPS on 435 of 987 sentences,exclude
```

Initially, this result seemed reasonable because the median difference showed the full 21,600-second shift. However, the problem was that once the later median had crossed over, several subsequent split positions produced the same score. Since the algorithm selected the earliest position, it incorrectly identified 16 March.

I noticed the problem when I checked the actual offsets after the detected change point. They contained a mixture of values around 1 second and -21,600 seconds, which meant the segment was not consistent.

I changed the scoring method to use the reduction in total absolute deviation instead of relying only on the difference between medians.

With this change, the algorithm identified 24 March, which matched the battery replacement date recorded in the maintenance log. It also changed the recommendation from `exclude` to `correct`, with an exact +6-hour adjustment.

This was important because the original approach would have resulted in 18 days of data being unnecessarily discarded, even though the readings could actually be recovered.

### (b) Peer comparison incorrectly flagged healthy stations

Another issue I encountered was when comparing each station against the median of the raw readings from all the other stations.

This approach made a genuine +6.5 hPa pressure change at S02 appear as false changes at S04 and S05.

One of the incorrect outputs was:

```text
S04,pressure_hpa,2025-03-21 16:30,…,step of -6.50 hPa against the rest of the network,correct
```

The problem was that pressure naturally varies with elevation. Across these stations, there is approximately a 150 hPa difference over 1500 metres of elevation.

When one station experiences a sudden change, it can also change which station becomes the median of the network. As a result, healthy stations can appear to have sudden changes even when their own readings have not changed.

The main indication that something was wrong was that three stations were being flagged at exactly the same time, with changes in opposite directions.

I corrected this by comparing each station with individual neighbouring stations first, then centring the differences before calculating the median. This made the comparison more reliable and reduced the number of false flags.

## 4. Next Year: Scaling to 500 Stations

If the system expands to 500 stations, manually reviewing every flag will become impractical. I would make a few changes to handle the larger volume of data.

**Automate basic checks**

Checks such as valid measurement ranges, stuck sensors, missing data, duplicate readings, GPS clock differences and incorrect station positions can be automated. These are objective checks and do not require someone to manually inspect every reading.

**Improve the output format**

Instead of generating a separate entry for every symptom, I would group related symptoms into a single fault report. Each report should include a confidence level and an estimate of the impact in terms of station-days of lost data.

The reports should then be sorted by their potential impact so that the most important issues are reviewed first.

**Improve station comparisons**

For 500 stations, comparing every station against one network-wide median would not be reliable. Stations can have very different elevations and environmental conditions.

I would instead compare each station against a small group of nearby stations selected using distance and elevation. This should provide more meaningful comparisons.

**Reduce unnecessary alerts**

I would remove single-sample spike alerts from the main fault reports. These can generate thousands of alerts every week, even though the individual readings can simply be dropped and counted without requiring manual investigation.

For repeated false positives, I would introduce alert suppression. Once a known fault has been reported, the system should identify it as an ongoing issue instead of repeatedly generating the same alert. I would also review checks that are frequently dismissed and reconsider whether they are useful.

**Keep important decisions under human control**

I would not automate the actual correction or removal of data. A correction is not just a mathematical operation; it involves making an assumption about why a reading is incorrect.

For example, changing a logger clock by six hours requires evidence that the clock is actually offset. Similarly, excluding a temperature channel requires confidence that the measurements are unreliable.

Every `correct` decision should therefore be approved by a person.

I would also avoid allowing the system to automatically dispatch technicians. As seen in the S07 example, deciding which fault requires a physical visit involves practical judgement that cannot always be obtained from the data alone.

## 5. Manual Calculation: Solar Noon at S04 on 20 March 2025

For S04, the longitude is **−105.146°**. Since all timestamps are recorded in UTC, the standard meridian is 0° (Greenwich).

I calculated the solar noon using the longitude correction and equation of time.

**Step 1: Longitude correction**

Since the Sun moves approximately 15° per hour:

\[
\frac{0-(-105.146)}{15}=7.0097\text{ hours}
\]

This gives:

\[
7.0097\text{ hours}=7\text{ h }00.6\text{ min}
\]

**Step 2: Equation of time**

For 20 March 2025, the day number is:

\[
N=31+28+20=79
\]

First, calculate B:

\[
B=\frac{360(79-81)}{364}=-1.978^\circ
\]

Using the equation of time formula:

\[
EoT=9.87\sin(2B)-7.53\cos(B)-1.5\sin(B)
\]

Substituting the values:

\[
EoT=-0.68-7.53+0.05
\]

\[
EoT\approx-8.2\text{ minutes}
\]

**Step 3: Calculate solar noon**

\[
UTC=12:00-\frac{longitude}{15}-EoT
\]

Substituting the values:

\[
UTC=12:00+7\text{ h }00.6\text{ min}+8.2\text{ min}
\]

\[
UTC=19:08.8
\]

Therefore, the calculated solar noon is approximately:

**19:09 UTC (13:09 local Mountain Daylight Time).**

**Why this calculation is useful**

Solar noon provides an independent way of checking the station's clock because the sunlight pattern is centred around the actual solar noon, which is determined by the Earth's position and not by the logger.

On the nearest clear day, 19 March, S04's solar irradiance reaches its peak at approximately 19:10 UTC. This is only about a minute away from my calculated solar noon, which supports the conclusion that both its clock and pyranometer are working correctly.

The same calculation also helped identify the problem at S06. Its irradiance peak occurs around 13:00 UTC, which is approximately six hours away from the expected solar noon. This provides further evidence of the six-hour clock offset identified in the other checks.