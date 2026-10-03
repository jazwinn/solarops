"""Illustrative reference documents, used as OFFLINE TEST FIXTURES.

The production knowledge base is the official LONGi and Huawei PDFs listed in
data/raw/docs/sources.json (fetched by scripts/fetch_docs.py). Those PDFs are not
committed, so the test suite instead chunks, ingests and retrieves these three small
original documents: they exercise the same code paths (numbered sections, Markdown
tables, cross-references between documents) with deterministic content.

They are original, illustrative text, not reproductions of the IEC standard, any
manufacturer's manual or any real warranty, and they are not ingested into the live
index. Each starts with a `key: value` front-matter block read by rag_pipeline/chunker.py.
"""

from __future__ import annotations

IEC_62446_DOC = """---
doc_id: iec_62446_safety_and_testing
doc_type: module
title: PV Array Safety, Commissioning and Periodic Testing (IEC 62446-1 / 62446-3 aligned field guide)
citation_prefix: IEC 62446-1
---

# PV Array Safety, Commissioning and Periodic Testing

> Synthetic field guide aligned with the intent of IEC 62446-1 (testing, documentation
> and maintenance) and IEC 62446-3 (outdoor infrared thermography). Paraphrased for
> training and demonstration purposes; always consult the official standard.

## 1 Scope

This guide defines minimum safety rules, electrical verification tests and infrared
inspection criteria for grid-connected PV arrays with DC system voltages up to 1500 V.
It applies to commissioning, periodic (annual) inspection and fault-driven
re-inspection of strings, combiner boxes and inverter DC inputs.

## 2 Terms and Definitions

| Term | Definition |
|---|---|
| String | Series-connected PV modules feeding one inverter MPPT input or combiner fuse |
| Voc | Open-circuit voltage of a module or string, in volts |
| Isc | Short-circuit current of a module or string, in amperes |
| Vmp / Imp | Voltage and current at the maximum power point |
| Thermal delta (delta T) | Temperature difference between an anomalous cell area and the reference (healthy) cell temperature of the same module |
| LOTO | Lockout-tagout: the controlled isolation and labelling of energy sources |

## 3 General Safety Principles

### 3.1 PV arrays cannot be switched off

A PV string is energised whenever it is illuminated. Opening the inverter DC switch
removes the load but does NOT de-energise the modules or the string cabling.
Personnel must treat every DC conductor upstream of an open isolator as live.

### 3.2 Qualified personnel

Only personnel trained in DC high-voltage work and arc-flash hazards may perform the
tests in Sections 5 to 7. A minimum of two persons must be present for any work on
systems above 600 V DC.

## 4 DC Isolation, Lockout-Tagout and PPE

### 4.1 DC isolation sequence

Isolation must always follow the load-break order below. Reversing the order risks
drawing a sustained DC arc.

1. Stop the inverter via the control panel or SCADA (inverter enters standby).
2. Open the AC breaker for the inverter.
3. Open the inverter DC load-break switch(es).
4. Verify with a DC clamp meter that the string current is below 0.5 A before touching any connector.
5. Only then open string fuses (fuse holders rated for no-load operation only) or disconnect MC4-type connectors.

### 4.2 Prohibited actions

- Never disconnect a PV connector, remove a string fuse or open a combiner disconnect while current is flowing (string current at or above 0.5 A).
- Never bypass, jumper or defeat a DC disconnect, an arc-fault circuit interrupter (AFCI) or an insulation-monitoring device to keep a string producing.
- Never work on a string with a suspected ground fault or line-to-line fault until the fault current path has been identified and the string is isolated at both ends.
- Never cut or splice DC cables on an energised string.

### 4.3 Lockout-tagout (LOTO) procedure

1. Notify the control room and record the work permit number.
2. Perform the isolation sequence in Section 4.1.
3. Apply a personal padlock and danger tag to each opened DC switch and the AC breaker.
4. Verify absence of current (below 0.5 A) with a clamp meter and absence of hazardous voltage between each conductor and earth with a CAT III 1500 V rated meter.
5. Cover or shade the affected modules with an opaque cover if conductors must be handled; a covered string still requires verification per step 4.
6. Remove locks only after all personnel have signed off and tools are clear; restore in reverse order (DC first, then AC, then inverter start).

### 4.4 Personal protective equipment

| Task | Minimum PPE | Arc rating |
|---|---|---|
| Visual / IR inspection, no contact | Safety glasses, insulated footwear | None |
| Measurement on de-energised (LOTO) circuit | Class 0 insulating gloves, safety glasses | 4 cal/cm2 |
| Measurement on energised DC up to 1000 V | Class 0 gloves with leather protectors, face shield, arc-rated clothing | 8 cal/cm2 |
| Measurement on energised DC 1000 V to 1500 V | Class 2 gloves with leather protectors, arc-flash hood | 25 cal/cm2 |

## 5 Insulation Resistance Testing

### 5.1 Test method

1. Isolate the string per Section 4.1 and apply LOTO per Section 4.3.
2. Short-circuit the string positive and negative together using a rated shorting switch, or test each pole separately to earth.
3. Apply the test voltage from Table 5.2 between the conductors and the earthed frame for at least 60 seconds.
4. Record the insulation resistance reading, ambient temperature and relative humidity.
5. Discharge the string capacitance through the tester before disconnecting the leads.

### 5.2 Minimum insulation resistance thresholds

| System voltage (Voc stc x 1.25) | Test voltage | Minimum insulation resistance |
|---|---|---|
| Below 120 V | 250 V | 0.5 MOhm |
| 120 V to 500 V | 500 V | 1 MOhm |
| Above 500 V (up to 1500 V) | 1000 V | 1 MOhm |

A reading below the minimum value is a failed test. The string must remain isolated
until the insulation defect (damaged cable, water ingress in a connector or junction
box, cracked backsheet) is located and repaired.

### 5.3 Wet insulation test

Where a dry test passes but intermittent low-insulation alarms persist, repeat the test
after wetting the array with a low-pressure water spray. A drop of more than 50 percent
from the dry reading indicates a moisture-related defect.

## 6 String Electrical Verification

### 6.1 Open-circuit voltage test

Measure Voc at each string under stable irradiance. Compare against the
temperature-corrected expected value (module Voc stc x modules per string, corrected
by the Voc temperature coefficient).

| Deviation from expected Voc | Interpretation | Action |
|---|---|---|
| Within plus or minus 3 percent | Normal | None |
| 3 to 5 percent low | Possible single bypassed or shaded module | Re-test, inspect shading |
| More than 5 percent low | One or more modules shorted, missing or a line-to-line fault | Isolate string, perform IR and insulation tests |
| Reversed polarity | Wiring error | Do not connect to inverter; correct wiring |

### 6.2 Operating current test

Measure string current under stable irradiance of at least 500 W/m2 (variation within
2 percent during the test). Strings of the same configuration on the same inverter
should agree within 5 percent. A string current below 0.5 A while peer strings
produce normally indicates an open circuit (blown fuse, disconnected connector,
broken cable or failed module interconnect).

### 6.3 Polarity and continuity

Polarity of every string must be verified before closing fuses or connecting to the
inverter. Continuity of protective earthing conductors must be below 1 Ohm from each
module frame to the main earthing terminal.

## 7 Infrared Thermographic Inspection

### 7.1 Measurement conditions

| Parameter | Requirement |
|---|---|
| Plane-of-array irradiance | At least 600 W/m2, stable within 10 percent |
| Wind speed | Below 28 km/h (Beaufort 4) |
| Array load | Inverter at MPP, not in standby or curtailment |
| Camera | Radiometric, thermal sensitivity 0.1 K or better |
| Viewing angle | Between 60 and 90 degrees to the module surface |

### 7.2 Hotspot thermal delta classification

Thermal delta is measured between the anomalous area and a healthy reference cell on the
same module, normalised to the inspection irradiance.

| Thermal delta (delta T) | Severity class | Required action |
|---|---|---|
| Below 10 C | Class 0 - normal | None |
| 10 C to 15 C | Class 1 - monitor | Re-inspect at next periodic inspection |
| Greater than 15 C | Class 2 - abnormal | Schedule investigation and repair within 30 days; check bypass diodes and soiling |
| Greater than 25 C | Class 3 - critical | Isolate the affected string within 24 hours (Section 4.1), replace the module; fire and backsheet burn-through risk |

### 7.3 Bypass diode and substring patterns

A uniformly heated one-third of a module (one substring) at 4 to 8 C above the rest of
the module indicates an active or short-circuited bypass diode. A short-circuited diode
reduces string Voc by roughly one third of one module Voc and must be confirmed by an
I-V curve trace. A heated junction box above 20 C delta T indicates a failing diode or
poor solder joint and is treated as Class 2.

## 8 Documentation and Re-commissioning

After any repair the string must be re-tested per Sections 5 and 6 before re-energising.
Record: string identifier, test results, IR images, module serial numbers replaced and
the LOTO permit number. Records must be retained for the life of the plant.
"""

INVERTER_MANUAL_DOC = """---
doc_id: inverter_fault_manual_sun2000
doc_type: inverter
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
"""

WARRANTY_DOC = """---
doc_id: pv_module_warranty_terms
doc_type: warranty
title: Crystalline PV Module Limited Product and Power Warranty (illustrative terms)
citation_prefix: PV Module Warranty
---

# Crystalline PV Module Limited Product and Power Warranty

> Illustrative warranty terms written for this demo. They do not represent any real
> manufacturer's warranty.

## 1 Definitions

| Term | Meaning |
|---|---|
| Module | A crystalline silicon PV module supplied under this warranty |
| Nominal power | The rated Pmax at STC printed on the module label |
| STC | Standard Test Conditions: 1000 W/m2, 25 C cell temperature, AM 1.5 spectrum |
| Warranty start date | The earlier of commissioning date or 6 months after delivery |
| RMA | Return Merchandise Authorisation issued by the manufacturer |

## 2 Limited Product Warranty

The manufacturer warrants that modules are free from defects in materials and
workmanship for 12 years from the warranty start date, including defects of the
junction box, bypass diodes, connectors, frame and backsheet, provided the modules are
installed and operated in accordance with the installation manual.

## 3 Linear Power Warranty

### 3.1 Guaranteed power degradation

The actual Pmax at STC will not be lower than 98.0 percent of nominal power at the end
of year 1. From year 2 to year 30 the annual power decline will not exceed 0.55 percent
of nominal power per year.

| End of year | Minimum guaranteed power (percent of nominal) |
|---|---|
| 1 | 98.00 |
| 5 | 95.80 |
| 10 | 93.05 |
| 15 | 90.30 |
| 20 | 87.55 |
| 25 | 84.80 |
| 30 | 82.05 |

### 3.2 Power measurement method

Power claims must be supported by STC flash-test measurements performed by an
accredited laboratory or by on-site I-V curve traces corrected to STC. A measurement
tolerance of plus or minus 3 percent is applied in favour of the manufacturer. Field
string-level SCADA data alone is not sufficient evidence for a power warranty claim.

### 3.3 Remedies for power shortfall

If a module falls below the guaranteed curve, the manufacturer will, at its option,
(a) supply additional modules to make up the power shortfall, (b) repair or replace the
module, or (c) refund the residual value of the shortfall.

## 4 Hotspot and Bypass Diode Defects

### 4.1 Eligibility criteria for hotspot claims

A hotspot is a warranty defect when ALL of the following are met:

1. The thermal delta is greater than 25 C measured under the conditions of IEC 62446-1 Sec 7.1 (irradiance at least 600 W/m2).
2. The anomaly persists after cleaning the module surface.
3. No external cause is present (shading, soiling, physical damage, or improper installation per Section 6).
4. The module is within the 12-year product warranty period.

Hotspots with a thermal delta between 15 C and 25 C are eligible only if they are
accompanied by a measured power loss greater than the guaranteed curve in Section 3.1
or by visible backsheet or cell discolouration.

### 4.2 Bypass diode failures

A short-circuited or open-circuit bypass diode is a product defect within the 12-year
product warranty, provided the diode failure was not caused by lightning, reverse
current from a line-to-line fault, or connector cross-mating. Evidence must include an
I-V curve showing the loss of one substring (approximately one-third of module Voc) and
an IR image of the junction box.

## 5 Claim and RMA Procedure

### 5.1 Notification period

Claims must be notified in writing within 60 days of the defect being discovered.

### 5.2 Required evidence

| Evidence | Required for |
|---|---|
| Module serial number and label photo | All claims |
| Radiometric IR image with irradiance and ambient temperature recorded | Hotspot and bypass diode claims |
| I-V curve trace corrected to STC | Power and bypass diode claims |
| Installation and commissioning records (IEC 62446-1 Sec 8) | All claims |
| Photos of mounting, clamping and connectors | All claims |

### 5.3 RMA steps

1. Submit the claim with the evidence in Section 5.2.
2. The manufacturer reviews within 30 days and either issues an RMA number or requests additional evidence.
3. Do not remove or ship modules before an RMA number is issued; removal must follow the site LOTO procedure.
4. Replacement modules are shipped within 45 days of RMA approval; removal and reinstallation labour is not covered unless agreed in writing.

## 6 Exclusions

### 6.1 Shading and soiling

The warranty does not cover power loss, hotspots or bypass diode failures caused by
partial shading from vegetation, structures, other rows (inter-row shading outside the
design envelope), snow, or soiling, including bird droppings and dust accumulation, or
by an array layout that exposes modules to recurring shading.

### 6.2 Improper installation and handling

The warranty is void for modules that were:

- clamped outside the clamping zones defined in the installation manual;
- connected with connectors of a different manufacturer or type (cross-mating);
- installed in strings exceeding the maximum system voltage;
- walked on, drilled, or mechanically loaded beyond the rated load;
- cleaned with abrasive tools or high-pressure water above 50 bar.

### 6.3 Electrical faults outside the module

Damage caused by line-to-line faults, ground faults or arc faults in field cabling,
inverter malfunction, reverse current exceeding the module's maximum series fuse rating,
lightning or grid surges is excluded.

### 6.4 Normal wear

Cosmetic changes that do not reduce power below the curve in Section 3.1, including
minor frame discolouration, are not defects.
"""

REFERENCE_DOCS: dict[str, str] = {
    "iec_62446_safety_and_testing.md": IEC_62446_DOC,
    "inverter_fault_manual_sun2000.md": INVERTER_MANUAL_DOC,
    "pv_module_warranty_terms.md": WARRANTY_DOC,
}
