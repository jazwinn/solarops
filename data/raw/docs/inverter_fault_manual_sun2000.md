---
doc_id: inverter_fault_manual_sun2000
doc_type: manual
title: SUN2000-Class String Inverter Fault and Troubleshooting Manual (illustrative)
citation_prefix: SUN2000 Manual
---

# SUN2000-Class String Inverter Fault and Troubleshooting Manual

> Illustrative service manual written for this demo for the SUN2000-class string
> inverters in the simulated fleet. Alarm IDs, thresholds and procedures are synthetic
> and are NOT the manufacturer's documentation.

## 1 Safety Notices

### 1.1 Residual DC energy

DC input terminals remain live whenever the connected strings are illuminated. After
the inverter DC switch is opened, wait at least 5 minutes for internal capacitors to
discharge before opening the inverter enclosure.

### 1.2 Connector handling

Never disconnect DC input connectors while the inverter is operating or while the
string current is 0.5 A or more. Follow the isolation sequence in IEC 62446-1 Sec 4.1
of the site safety guide.

## 2 Supported Models and DC Ratings

| Model | Max DC input voltage | MPPT voltage range | Strings per MPPT | Max current per MPPT | Typical modules per string |
|---|---|---|---|---|---|
| SUN2000-100KTL-M1 | 1100 V | 200 V to 1000 V | 2 | 26 A | 22 |
| SUN2000-215KTL-H3 | 1500 V | 500 V to 1500 V | 3 | 30 A | 28 |
| SUN2000-330KTL-H1 | 1500 V | 500 V to 1500 V | 4 | 65 A | 30 |

## 3 Alarm Reference

### 3.1 DC-side alarm codes

| Alarm ID | Name | Severity | Likely cause |
|---|---|---|---|
| 2001 | High string input voltage | Major | Too many modules per string or very low ambient temperature |
| 2002 | DC arc fault | Major | Loose or damaged DC connector, cable insulation breakdown |
| 2011 | String reverse connection | Major | Swapped polarity on a string input |
| 2012 | String current backfeed | Warning | A string with reduced Voc (shorted modules, line-to-line fault) receives current from parallel strings |
| 2013 | Abnormal string power | Warning | Shading, soiling, hotspot degradation or partial module failure |
| 2015 | PV string loss | Warning | Open circuit: blown fuse, disconnected connector, broken cable |
| 2021 | AFCI self-check failure | Major | Arc detection circuit fault; inverter will not restart |
| 2062 | Low insulation resistance | Major | Ground fault, water ingress, damaged cable |

### 3.2 Alarm escalation rules

Warning-level alarms that persist for more than 3 consecutive days at irradiance above
300 W/m2 are escalated to Major and require a site visit within 72 hours.

## 4 String Monitoring Thresholds

### 4.1 String current imbalance

The inverter compares each string current to the mean current of the other strings on
the same MPPT, evaluated only when irradiance is above 300 W/m2 for at least 30 minutes.

| Current deviation from MPPT peers | Classification | Alarm |
|---|---|---|
| Within 10 percent | Normal | None |
| 10 to 25 percent low | Moderate imbalance - shading, soiling or degradation | 2013 Abnormal string power |
| More than 25 percent low | Severe imbalance - hotspot, failed module or substring loss | 2013 escalated to Major |
| Below 0.5 A while peers exceed 3 A | String loss - open circuit | 2015 PV string loss |
| Negative current below -1 A | Backfeed - reduced string voltage | 2012 String current backfeed |

### 4.2 String voltage imbalance

| Voc deviation from expected (temperature corrected) | Interpretation |
|---|---|
| Within 5 percent | Normal |
| 5 to 15 percent low | Bypassed modules (heavy shading or failed bypass diode) |
| More than 15 percent low | Line-to-line fault or multiple shorted modules suspected |

### 4.3 Voltage ratio diagnostic

The ratio Vmp / Voc for a healthy crystalline string is typically 0.80 to 0.86. A ratio
below 0.72 at normal Voc indicates bypass-diode activation from partial shading. A ratio
close to 1.0 with near-zero current indicates the string is not delivering current
(open circuit at the inverter side).

## 5 Arc-Fault (AFCI) Shutdown and Recovery

### 5.1 Automatic response

On detecting a DC arc signature the inverter stops conversion within 2.5 seconds, opens
its internal DC relays and raises alarm 2002. Automatic restart is blocked.

### 5.2 Recovery procedure

1. Do not reset the alarm remotely until the site has been inspected.
2. Isolate the inverter per IEC 62446-1 Sec 4.1 and apply LOTO.
3. Inspect all DC connectors on the affected MPPT for discolouration, melting or loose crimps; replace any damaged connector pair with matching manufacturer and type.
4. Perform an insulation resistance test on each affected string (IEC 62446-1 Sec 5.2).
5. Clear alarm 2002 locally on the inverter display, then restart and monitor for 30 minutes.
6. If alarm 2002 recurs within 24 hours, keep the MPPT isolated and escalate to the inverter service partner.

The AFCI function must never be disabled to keep production running.

## 6 Troubleshooting by Fault Class

### 6.1 Open circuit / string loss

Symptoms: string current below 0.5 A while peers are normal; Vmp at or near Voc or at the
MPPT bus voltage; alarm 2015.

1. Check SCADA for the string fuse status at the combiner or inverter input.
2. Isolate per IEC 62446-1 Sec 4.1 and verify current below 0.5 A.
3. Test the string fuse for continuity; a blown fuse requires root-cause analysis (ground fault or backfeed) before replacement.
4. Measure Voc at the string connectors; zero voltage indicates a break in the module chain - walk the string and inspect each interconnect.
5. Replace damaged connectors or cables, re-test per IEC 62446-1 Sec 6, and restore.

### 6.2 Line-to-line fault

Symptoms: Voc more than 15 percent below expected; possible backfeed alarm 2012; possible
low-insulation alarm 2062; normal or elevated current on the faulted string.

1. Treat as a hazardous fault: an internal short can sustain current from parallel strings even after the inverter stops.
2. Isolate the whole MPPT per IEC 62446-1 Sec 4.1, and open the string fuses of the faulted string at both ends.
3. Perform insulation resistance testing (IEC 62446-1 Sec 5.2) and measure Voc of each string section to locate the fault.
4. Inspect cable routes for mechanical damage, rodent damage and pinched conductors at tray transitions.
5. Do not re-energise until the fault is repaired and the string passes all Section 6 tests of IEC 62446-1.

### 6.3 Partial shading and mismatch

Symptoms: Vmp / Voc ratio below 0.72 with normal Voc; current deviation 10 to 25 percent;
alarm 2013; pattern repeats at the same time of day.

1. Correlate the alarm timestamps with the sun position to identify the shading object.
2. Inspect for vegetation, soiling, bird droppings, or new structures.
3. Remove the shading cause; schedule module cleaning if soiling exceeds 5 percent loss.
4. If the pattern persists with no external cause, perform an IR inspection to rule out failed bypass diodes (IEC 62446-1 Sec 7.3).

### 6.4 Hotspot and degradation suspicion

Symptoms: string power more than 10 percent below peers with normal Voc; elevated module
temperature relative to ambient for the irradiance level; alarm 2013.

1. Schedule an IR inspection under the conditions of IEC 62446-1 Sec 7.1.
2. Classify each anomaly using IEC 62446-1 Sec 7.2.
3. For thermal delta greater than 25 C, isolate the string within 24 hours.
4. Collect IR images, I-V curves and module serial numbers for a warranty claim (PV Module Warranty Sec 5.2).

### 6.5 Low insulation resistance

Symptoms: alarm 2062 at morning start-up, often clearing as the array dries.

1. Note the reported insulation value and the time of day.
2. Perform dry and wet insulation tests per IEC 62446-1 Sec 5.3 on each string of the affected inverter.
3. Replace connectors or cables with damaged insulation; do not bypass the insulation monitoring function.

## 7 Restart Checklist

| Check | Acceptance criterion |
|---|---|
| Insulation resistance | At or above the minimum in IEC 62446-1 Sec 5.2 |
| String Voc | Within 5 percent of expected and of peer strings |
| String polarity | Verified correct |
| Active alarms | None at Major severity |
| LOTO | All locks removed and permit closed |
