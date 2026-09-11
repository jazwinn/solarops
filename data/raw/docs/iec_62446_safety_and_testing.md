---
doc_id: iec_62446_safety_and_testing
doc_type: standard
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
