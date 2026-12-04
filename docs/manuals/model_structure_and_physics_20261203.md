# MAPLE-SYRUP: model structure, governing relationships and numerical methods

*Sediment Yield, Runoff, and Underground Plumbing — current-methods edition, prepared 2026-12-03.*

## Current methods and status (2026-12-03)

This edition retains the source-specific base formulations and qualification histories of Sections 1–15 and the appendices, and identifies current updates where they apply, particularly Section 14.2. Sections 16–18 describe the later field studies, completion limit and remaining work. Read this section first; an earlier qualification is not relabelled as qualification of the current whole system.

**What is current.**

- *Pond hydraulic options and the parameter-file command (new, 2026-12-03; Section 8.4–8.5).* The positivity-preserving **donor limiter is now the default** of the local-inertial Pond control. An explicit `"off"` remains available as the historical operator. The explicit method resolves an omitted limiter to `off`. Method 5 and implicit pressure keep their own positivity treatment: Method 5 has no limiter, friction or damping-weight option, and implicit pressure has a limiter and a friction option with one allowed value each (`"off"`, implicit quadratic) and no weight. The q-centred damping weight stays 1.0 unless chosen (0.7 to 1.0). Native Windowed storage with a floating vertical and the donor limiter is refused with an explicit-off message. The command `maple-syrup-pond --config run.yaml` runs the real `PondEvent` from one strict YAML file on a verified Plot 1-schema case (bucket column, Dense bed); floating/layered soil and Windowed storage remain Python-API features. Root independently verified the corrected source: the command's test directory on the CPU (68 passed, 1 skipped), the GPU selection on one physical GPU (3 passed, each solver compared per field with the CPU at the existing contracts) and the native active four-face donor control on CPU and GPU. The publication author ran no GPU. This is bounded evidence and not a full-suite-green claim (`docs/pond_publication_qualification.md`).
- *Documented source.* Integration parent (BASE) `2beee2a31f7b599f4dc673d3e7d4d30f79ccd022`; the package digest below is the exact code identity and the publication is the Git commit that contains this documentation; production SYRUP package of 189 files, SHA-256 `32ffbdb3ee52ecf59e4bc2df86efa27cef51fb6cba48c7204b3e76687212d68b`, paired with native MAPLE `9f466d2c` (412-file package `fbc504bb…`). The preceding documented identity of the 2026-11-30 edition was main `96df0cfb63bf13794d5d06608a4ffe6a5b52bd3b` with the 181-file package `b9cf01c1ca434b9a66c6bd69be8e1b118e344064a766087c4dfe884353972625` (a runtime reconciliation that changed no physics). The 189-file package adds the Pond options, the default donor limiter and the parameter-file command; it is a new source identity and not a newly accepted whole coupled system. The earlier 188-file candidate source `47b8b5a7…` carries the options' own GPU and layered qualification. The qualification sources named in Sections 13 to 15 (C1, N15, Phase 2, Phase 2.5) are **historical reproduction sources**: each keeps its own identity and bounded qualification, and none of them is relabelled a current full qualification.
- *Field capacity.* In native texture-derived mode the default field capacity is the final density-adjusted Saxton and Rawls (2006) content at 33 kPa, θ₃₃ (Section 14.2). The earlier Tietjen 6 kPa rule is deprecated and exists only as an explicit, warned method kept for reproduction. A measured or prescribed field capacity remains authoritative.
- *Conductivity.* The Tietjen/EcoHyD conductivity construction and default K are unchanged. The Saxton–Rawls unsaturated conductivity is documented only as an unadopted comparison, and gravity above field capacity remains the bucket cascade (Section 14.2).
- *Case preset versus model default.* The JORN three-layer preset (field capacity 0.10 in all layers, evaporation stress 0.30255, E = 1, d = 0.0010239461376024856, harmonic 1× SR33 Ks-derived interface K) is a case-level user choice for future JORN runs, not a calibration, not a global default and not a MOAB default (Section 16.3).
- *Phase 3.* The observed-profile work has progressed from a plan to dry-window calibrations and 160-day JORN rain sensitivities. They are mechanism diagnostics and sensitivities, not independent field validation (Section 16).
- *Completion.* The completion of a closed pond has a documented limit: a small communicating closed basin did not certify quiet within the recorded test windows, while a one-wet-cell variant passed (Section 17); a bounded passing result for the implicit-pressure option on the four original communicating controls is recorded in Section 17.5.
- *Coupling.* MASY is currently testing a rain–wind–rain case; the user regards this as a sufficient present coupling exercise. That is a status record, not a passed acceptance (Section 17.4).

**Unchanged rules.** MASY schedules; SYRUP is the one authoritative water inventory and owns routing, splash and sediment-transport laws; LEAF supplies plant demand and withdrawal requests and growth; MAPLE owns the bed and wind. Wind, rain and interevent intervals never overlap, and evaporation, transpiration and growth run only in interevent intervals (never during wind, rain or recession; nothing is caught up). There is no root compensation or plasticity; withdrawals share the available water by proportional depth and cell competition against the single water inventory.

**What is not claimed.** No independent field validation; no inferred physical diffusivity; no general current-source large-domain performance or memory-fit acceptance (existing timings remain dated and case-specific); no general repeated-storm Green–Ampt drying recovery; no whole scheduled three-model acceptance. The short status page `docs/current_status.md` tracks these items.

## Abstract

MAPLE-SYRUP represents rainfall-driven runoff, soil-water exchange and size-selective sediment redistribution on an evolving granular surface. Its central idea is to combine MAHLERAN-inspired detachment and transport-distance relationships with MAPLE's finite sediment inventory. Material is detached from the current surface composition, moves at a grain-specific virtual velocity, and has an exponential probability of deposition with distance. MAPLE supplies the active layer, buried voxel column, availability rules, conservation accounting and CPU/GPU array infrastructure. SYRUP supplies rainfall, water routing and water-driven transport. Two hydraulic formulations are available: a directed, MAHLERAN method-5 formulation, and an explicitly selected local-inertial pond formulation that permits filling and overflow. These formulations share empirical erosion relationships but are different numerical models. This account states their equations, update order, parameter conventions, boundaries and end-of-event assumptions, followed by a compact reconstruction specification.

This document has two parts that refer to different committed sources. Sections 1 to 12 describe the surface-erosion formulation of the **historical reference release**, SYRUP **{{surface_syrup_commit}}** with qualified native MAPLE **{{surface_maple_commit}}** (package-content SHA256 values `c650b786b03601c601b47182f8e3b24b8ad87f9b55b40770d4a38b13cb254392` and `af54626ab432670539ed71480fd884f13581dfdfcfec63d7c85053ca215adfec`); these are unchanged. Section 13 describes the layered subsurface water formulation of the **subsurface release**, SYRUP **{{syrup_commit}}**, with LEAF **{{leaf_commit}}** and the historical, explicitly pinned native MAPLE **{{maple_native_commit}}**; it is not an update of the earlier release and does not use the latest MAPLE. Its component-level qualification is bounded and is stated, with limits, in Section 13.10. Historical notes in the repository describe earlier milestones; the pinned implementations define the model discussed here. The sources named in this paragraph and in Sections 13 to 15 are the pinned **historical** reproduction sources; the present methods and defaults are those of the section above and of Sections 14.2, 16 and 17.

## 1. Purpose and model family

The model is intended to study runoff and the redistribution of mixed sediment while allowing the landscape left by one event to influence the next. It is a water extension of MAPLE, not a separate aeolian implementation. Wind physics remains in MAPLE. A wrapper such as MASY may alternate wind and water events, with one shared bed passed between them; the processes do not run simultaneously. The letters in SYRUP stand for Sediment Yield, Runoff, and Underground Plumbing. In the historical surface release, plant uptake, plant growth, nutrient cycling and full ecohydrology are not implemented in the water model described here. Prescribed vegetation cover can affect rain energy, but it does not grow.

It is essential to specify which member of the model family is being used. Their equations and outputs cannot be treated as interchangeable.

| Formulation | Water movement | Sediment and bed | Intended use |
| --- | --- | --- | --- |
| Legacy replay | MAHLERAN-inspired directed routing on fixed terrain | Fixed composition, unlimited pickup supply, source-assigned deposition walk and a legacy mobile-pool solve | Comparison with legacy MAHLERAN; includes explicit artificial clipping-source accounting |
| Conservative method-5 event | Directed D4 routing with Crank–Nicolson water balance | Current MAPLE inventory; characteristic distance transport by default; evolving bed | Conservative event CLI, Dense or resident-window storage |
| Pond/splash event | Local inertia on signed D4 faces; filling, reversal and overflow | Same native inventory and empirical wet laws; multi-face characteristic transport; optional direct dry-cell splash | Explicit Python API; Dense or resident-window bed |
| Hydraulic candidates | Explicit kinematic wave or local inertia | No sediment exchange or evolving bed in their standalone driver | Water-only numerical and performance experiments |
| Layered subsurface water (Section 13) | Local-inertial surface router with a persistent multi-layer soil column, interevent evaporation and LEAF withdrawals, on a dated calendar | Fixed bed; no sediment transport in the scheduled run | Bounded subsurface-release runs of the scheduled water command; not the erosion model |

The conservative method-5 formulation is the main CLI water model. The pond formulation is selected explicitly, either through the Python API or, for a verified Plot 1-schema case with the bucket column and Dense bed, through the parameter-file command `maple-syrup-pond` (Section 8.5); its three hydraulic options (local inertia with the default donor limiter, Method 5, implicit pressure) are all available there. The generic benchmark command defaults to legacy replay; this default is not a statement that replay is the conservative production model.

The scientific starting point is the transport-distance framework of Wainwright et al. (2008). Citations below identify the origin of individual relationships; they do not imply that SYRUP duplicates every equation or numerical choice in those publications. Where MAHLERAN reanalysed data, altered units or retained a particular code convention, that distinction is stated. MAPLE and SYRUP source citations identify implementation choices for which a scientific paper is not the source.

![Figure 1. The conservative event updates one native MAPLE bed. The water-movement box selects directed method 5 or the explicit pond formulation; their hydraulic equations remain distinct.](assets/model_flow.png)

## 2. Spatial discretization and state

### 2.1 Grid, classes and units

The domain is a regular square grid with cell width Δx and area A = Δx². Arrays are south-first: row zero is the southern row; columns increase eastward. The legacy ASCII terrain is north-first and is reversed exactly once during import. A one-cell terrain ring provides boundary elevations but is not an erodible sediment reservoir. The active mask identifies computed cells. Inactive holes are excluded from exchange; a finite nodata sentinel must be explicitly identified rather than allowed to act as a deep depression.

All physical runtime arrays use double precision. Lengths and depths are in metres, time in seconds, sediment mass in kilograms, water volume in cubic metres, and unit-width discharge q in m²/s. Total outlet discharge is unit discharge multiplied by face width and summed over outlets. Empirical relationships with mm, cm, hours or grams are evaluated with the explicit conversions below. In particular, bulk density and particle density have different roles.

| Symbol | Meaning |
| --- | --- |
| h; S | Surface-water depth; retained soil-water depth (m) |
| P, J, D, O | Rain input, intake, drainage and saturation return over a step (m) |
| q; u | Unit-width water discharge (m²/s); water speed (m/s) |
| s; f; k | Held slope; Darcy friction factor; conveyance in equation (5) |
| aᵢₖ; bᵢᵥₖ; Mᵢₖ | Active-layer, buried-voxel and mobile class mass (kg) |
| Fₖ; Pₖ | Current active-layer class fraction; requested or actual pickup, explicitly identified (kg) |
| v_s; L; x | Virtual sediment speed (m/s), mean travel distance (m), within-cell progress (m) |
| ρ_p; ρ_b; Δx | Particle density, bulk density (kg/m³), cell width (m) |

Grain classes are ordered from fine to coarse. A cell stores active-layer class masses aᵢₖ, buried voxel masses and a mobile waterborne pool Mᵢₖ. Surface-water depth hᵢ, retained soil-water depth Sᵢ and hydraulic discharge are separate state. The transport phase describes where mobile mass lies within a cell; it is a distribution of MAPLE's mobile mass, not a second inventory. Further state includes sediment-velocity memory, cumulative water and sediment ledgers, adaptive stepping state, the held hydraulic terrain and the quiet-period monitor.

### 2.2 One native bed and its active layer

A mixed surface layer above stratified substrate follows the active-layer concept associated with Hirano (1971). MAPLE's finite voxel inventory, availability caps and the refill/burial sequence below are its own discrete realization (MAPLE, 2026, pinned source), rather than an implementation of Hirano's original river-bed equations.

MAPLE partitions solid mass into a well-mixed active layer over a subactive voxel column. Its target active-layer mass is ρ_b A H_a, where ρ_b is bulk density and H_a the prescribed active-layer thickness. Erosion first obeys the same availability cap used by the wind model: requested water removal cannot exceed the currently available share. Bound material is not made available automatically. It is then capped independently for each class at what the active layer holds before replenishment. A request for a fine class cannot mine arbitrarily far into the column to find that class.

After removal, the total active-layer deficit is replenished with the physically contiguous mixed material immediately underneath. If the column runs out, the layer remains underfilled and the deficit is reported. Replenished material becomes available for subsequent calls; it does not satisfy additional selective pickup in the same call. Deposition adds the actual incoming class vector to the active layer. Material above the target mass is buried as a proportional mixture of every class. All updates use actual placed or extracted mass, including reported sub-resolution residuals; requested transfer is never substituted for actual transfer.

The availability split is updated against the new layer's actual holdings. A configured fallback fraction is used when a newly supplied class had no previous surface fraction to inherit. The corrected Plot1 recipe starts with every class 100% available. Availability is not used as a substitute for MAHLERAN pavement or vegetation effects.

Physical elevation follows total solid mass, including both active and buried material:

$$
zᵢ = z_base + (Σₖ aᵢₖ + Σᵥₖ bᵢᵥₖ) / (ρ_b A).                         (1)
$$

The water laws convert empirical solid-volume detachment to mass with particle density ρ_p. MAPLE converts that mass to bed height using ρ_b. For Plot1, ρ_p = 2650 kg/m³ and ρ_b = 1250 kg/m³; equal removed mass therefore produces 2.12 times the elevation change obtained by converting it with particle density. This is a documented morphological difference from legacy MAHLERAN, not a mass-balance error.

Equation (1) describes current physical elevation. MAPLE's separately committed elevation is a deliberately lagged `reference_elevation_m + elevation_offset_m` view, updated at accounting commits. The hydraulic geometry can be held longer still. The net gate compares the current native physical surface with the surface of the last actual hydraulic build; these three uses of elevation must not be conflated.

### 2.3 Dense and resident-window storage

Dense storage holds the whole voxel column in memory. Resident-window storage keeps a small band near the surface in the active array namespace and preserves deeper material in immutable host-side store versions. Replenishment and burial access only the involved columns. Maintained prefix/height packets support elevation queries without scanning every buried voxel. Pending exact changes are accumulated in a bounded journal and published at explicit boundaries. Full chunks and exact overlays are alternative persistence encodings; they do not change the intended bed physics.

Changing storage is not permission to discard tiny changes or old referenced state. Checkpoints may reference immutable external deep-store files, which must be retained. Compact ledgers store selected spatial process arrays, while process totals retain canonical seven-process indexing, including surface creep. A compact storage slot is not the canonical process index. Dense and resident-window integration have been tested, but identical physical intent does not imply universal bitwise CPU/GPU equality or that a large storm fits in memory.

## 3. Rainfall and soil-water exchange

### 3.1 Forcing semantics

A rainfall record defines a piecewise-constant intensity. Its initial clock is event time zero. A subsequent record with clock Tₖ specifies the intensity over the interval ending at Tₖ. The conversion from mm/h to m/s is 10⁻³/3600. Local rainfall equals this time-dependent rate multiplied by the supplied nonnegative spatial scaling. Inactive cells receive no input. Rain is integrated exactly over record intervals and stepping is split at each rate change, rather than delaying a change by one numerical step. After the record ends, the rainfall rate is zero and recession may continue.

The record convention is (Tₖ₋₁,Tₖ]. A step beginning exactly at Tₖ uses the next interval's rate through the explicit `rate_after` evaluation; isolated endpoint values are not allowed to introduce an extra interval of rain. Clock parsing allows one midnight rollover only when the unwrapped forward gap is less than 12 hours. Other decreasing or repeated clocks are refused.

An explicitly matched benchmark can instead use the rainfall actually applied by a legacy execution. Such a capture can include MAHLERAN's switching lag. It is a distinct, hashed forcing input; the original imported rainfall is not silently rewritten. Conductivity, antecedent moisture and the forcing convention must all match before interpreting a Fortran comparison.

### 3.2 Retained soil-water column

The soil state S is retained water expressed as an equivalent depth. It includes antecedent water and decreases through drainage; it is not cumulative infiltration since storm onset. For soil thickness L_s, saturation θ_s and initial moisture θ₀, S_max = θ_s L_s and S₀ = θ₀ L_s. Current volumetric moisture is θ = S/L_s.

For a constant-rain step Δt, let P = rΔt and W = h + P. The effective infiltration parameter K is K_sat in model 1. In model 2, while local rain is positive, K = λ[1 − exp(−r/λ)]; in rain-free steps it is K_sat. The pavement relationship is evaluated in its authored units:

$$
λ_mm/s = −0.022891667 ln(p) − 0.098575   if p > 0; otherwise 0.16,
p = pavement_percent × 10⁻⁴;       λ = 10⁻³ λ_mm/s.                 (2)
$$

The capacity has the Smith–Parlange infiltration form (Smith and Parlange, 1978), as adapted in MAHLERAN's `infilt.for`. Equation (3) reproduces that implementation using retained soil water, rather than asserting identity with the original cumulative-infiltration theory. The rain-dependent effective K is described in the MAHLERAN source as a Hawkins-type exponential relationship. The same functional form is presented and experimentally evaluated by Stone et al. (2008, equation 2). The pavement regression for λ in equation (2), its coupling to the capacity, and the finite-column drainage/overflow rules are MAHLERAN parameterizations (MAHLERAN 1.2.3 source); they are not all equations from Smith and Parlange:

$$
x = S / [(ψ + h)(θ_s − θ)],       f = K / [1 − exp(−x)].            (3)
$$

Here ψ is suction head. The denominator is evaluated with −expm1(−x). If K = 0, capacity is zero. If the capillary denominator (ψ+h)(θ_s−θ) is zero, capacity is K. If x is zero while that denominator and K are positive, capacity is unbounded and all available surface water can infiltrate. These limits prevent accidental 0/0 values; they do not remove water.

The update takes intake J first, then drainage based on pre-step moisture, then saturation return O:

$$
J = min(W, fΔt),
D = min[(S/S_max) K_sat c_d Δt, S + J],
O = max(S + J − D − S_max, 0),
S′ = min(S + J − D, S_max),       h_c = W − J + O.                  (4)
$$

Net infiltration is J−O. Water balance is h_c + S′ + D = h + S + P for each cell. Drainage leaves the modeled column; there is no lateral groundwater or storm evapotranspiration. Negative conductivities are rejected. The deterministic Plot1 mean replaces the original normal draw that could produce negative K_sat. RFID uses the documented native setup-derived conductivity, not a generic copy of Plot1's value.

For numerical reproduction, the source evaluates the equivalent surface update in branches: retained surface is exactly zero when J≥h+P, otherwise max[h−max(J−P,0),0]; then h_c=(retained surface + max(P−J,0))+O. It uses this grouping so retained surface and h_pre have coherent rounding. Independently evaluating (h+P)−J can give different last bits even though equation (4) is the same water balance.

Keeping retained water in equation (3) follows MAHLERAN's implementation, but differs from treating its infiltration variable as cumulative storm intake. With wet antecedent Plot1 conditions, capillary enhancement is small. This is a model limitation that matters when interpreting early runoff. Other deliberate changes are local-cell rain in the model-2 condition, explicit nonnegative limits and coherent water accounting; known legacy setup mistakes are not copied.

## 4. Directed MAHLERAN-inspired hydraulics

### 4.1 Routing geometry and constitutive law

The hydrological lineage is MAHLERAN's distributed runoff model (Wainwright and Parsons, 2002); the exact graph, edge rules and constitutive-law implementation described here are taken from the reference source. That paper provides the hydrological context, not a claim of identity with SYRUP's corrected water accounting.

The method-5 graph sends each active cell to the lowest strictly lower D4 neighbor. Candidate neighbors are tested north, east, south and west with strict comparison, fixing the treatment of ties. Elevations are compared in legacy millimetre arithmetic. The slope is the elevation drop divided by cell width. Inactive slopes are zero; the literal legacy slope cap replaces slopes above 1000 by 1. At an exporting cell the legacy edge rule can copy the opposite interior neighbor's slope if its own is larger or zero, in north-to-south then west-to-east order. A receiver must be another active cell or an explicitly designated export receiver.

The Darcy–Weisbach shallow-water friction relation can be written as S_f=f q|q|/(8g h³) (Kirstetter et al., 2016, equation 10). The Darcy–Weisbach law is already used in MAHLERAN; Kirstetter is cited for this friction-slope form. Setting its positive-flow friction slope equal to the held bed slope yields the kinematic law used here:

$$
kᵢ = √(8g sᵢ/fᵢ),       qᵢ(h) = kᵢ h³ᐟ²,       uᵢ = kᵢ√h.        (5)
$$

Here s is the held routing slope, f the Darcy friction factor, g = 9.81 m/s² and u water speed. Friction factors below 0.1 are refused rather than reproducing MAHLERAN's post-solve friction floor. The strict graph refuses pits and flats. Explicit opt-ins can represent them as terminal storage cells with no outgoing conveyance; this stores water and settles sediment but cannot simulate overtopping. True filling and overflow require the pond formulation in section 8.

### 4.2 Infiltration-to-routing coupling and the Crank–Nicolson solve

The time-centred averaging of old and new fluxes follows Crank and Nicolson (1947). The directed nonlinear sweep, root controls and paired post-infiltration face fluxes below are the MAHLERAN/SYRUP discretization of water continuity; they are not claimed to appear in that original heat-conduction paper.

The complete step starts from old surface depth h, retained soil water and old discharge q_prev. After equation (4), define the old routing depth h_pre = max[h − max(J−P,0),0]. The old discharge is selected in this order: zero if J ≥ h+P (complete run-on infiltration); otherwise q_prev if J ≤ P; otherwise k h_pre³ᐟ². A receiver's old inflow is the sum of these same donor discharges. This coherent shared-face choice corrects the legacy use of stale old inflow after infiltration has changed donor outflow.

Cells are solved upstream first. Donor sums use south, west, north, east order. With c = Δt/(2Δx):

$$
Rᵢ = h_c,ᵢ + c(Q_in,old,ᵢ + Q_in,new,ᵢ − q_old,ᵢ),
find y ≥ 0 such that y + c kᵢ y³ᐟ² = Rᵢ,
q_new,ᵢ = kᵢ y³ᐟ²,       h_new,ᵢ = Rᵢ − c q_new,ᵢ,
Fᵢ = A c(q_old,ᵢ + q_new,ᵢ).                                    (6)
$$

F is the water volume delivered to the receiver or exported in the step. Its paired use on both sides of a face is what closes water balance. Instantaneous outlet discharge is a separate diagnostic; endpoint discharge times Δt is not substituted for F.

Bisection brackets y in [0,R] and by default performs 40 iterations, selecting the lower bracket endpoint for the flux. Storage is computed from the conservative identity, while |h_new−y| is checked against the 10⁻¹¹ m root tolerance with the implementation's roundoff allowance. Safeguarded Newton solves the same equation with derivative 1+(3/2)c k√y, retains the proven bracket and falls back to bisection when necessary. The source defines its stopping and failure rules; it must not be replaced by an unconstrained library root solver when seeking the same numerical result.

The old-flow Courant number is q_old Δt/(h_pre Δx), with a dry branch handled explicitly. The default maximum is 1; the accepted range does not exceed 2. A step that violates the allowed Courant condition or has a negative right-hand side is rejected and retried from the original state at smaller Δt. Root nonconvergence, invalid input or failed conservation is a genuine error, not permission to clip depth to zero.

### 4.3 Explicit kinematic candidate

The standalone `explicit` hydraulic experiment uses the same held graph and equation (5), but computes q from h_c at the beginning of lateral redistribution. It sends Fᵢ=ΔtΔx kᵢh_c,ᵢ³ᐟ² once to the receiver, then sets h_new,ᵢ=h_c,ᵢ+(Σ_donorsF−Fᵢ)/A. It has no old-flux Crank–Nicolson term and no nonlinear root solve. Its characteristic-wave bound is (3/2)k√h_c Δt/Δx≤C_max, where C_max defaults to 0.5 and cannot exceed 0.5. This is a first-order explicit water model, not a faster root solver for equation (6). The standalone local-inertial experiment uses section 8's face formulation with its own stated lagged-friction default. Neither water-only experiment changes the bed.

## 5. Detachment from the current surface

### 5.1 Composition and hydraulic regimes

For each class, the surface fraction is Fₖ = aₖ/Σaₖ, with all fractions zero on an empty layer. The median diameter is interpolated in the cumulative fine-to-coarse fractions. At the first cumulative fraction Cⱼ ≥ 0.5, use D₁/(2C₁) for j=1, otherwise Dⱼ₋₁ + (Dⱼ−Dⱼ₋₁)(0.5−Cⱼ₋₁)/(Cⱼ−Cⱼ₋₁). If 0.5 is never reached, including an empty cell, use the largest diameter. Thus selective erosion changes both pickup fractions and the median controlling transport.

The hydraulic indicators are shear velocity u* = √(ghs), Reynolds number Re = uh/ν and stream power ω = ρ_w ghu s, with ν = 1.003×10⁻⁶ m²/s and ρ_w = 1000 kg/m³. For method 5, s is the held bed routing slope. Pond flow supplies distinct friction-based shear and power slopes, described below.

In the conservative directed event, wet-law h is the new conservative storage depth, while u=k√y uses the root's flow depth y from equation (6). They are not replaced by k√h_new; their small root residual is explicitly checked. Replay can select a different depth time level as described in section 12.5.

| Condition | Detachment | Transport relationship |
| --- | --- | --- |
| h = 0 | No wet detachment; optional direct rain splash is separate | Mobile material settles |
| h > 0, rain > 0, Re ≤ 500 | Raindrop-assisted | Diffuse |
| h > 0, rain > 0, 500 < Re < 2500 | Raindrop plus flow | Diffuse |
| h > 0, rain = 0, 500 < Re < 2500 | Flow | Concentrated |
| h > 0, Re ≥ 2500 | Flow | Concentrated or suspended, by class |
| h > 0, rain = 0, Re ≤ 500 | None | Decaying sediment-velocity memory, no new distance hazard |

The exact inequalities matter at Re = 500 and 2500. Dry means exactly zero depth for regime selection, not a user-chosen small-depth cutoff.

This regime division follows the MAHLERAN framework of Wainwright et al. (2008); the precise endpoint tests are implementation rules in `sediment_physics.py` and the reference `route_sediment_xml.f90`. These Reynolds thresholds organize the empirical erosion laws and should not be read as universal transition criteria for every rough overland flow.

### 5.2 Rain-assisted pickup

Rain energy KE is in J m⁻² mm⁻¹, intensity I in mm/h, local rain rate r_mm in mm/s, and prescribed cover V in percent. The logarithmic model is max(11.9+8.73 log₁₀I,0)(1−0.0081V). The default exponential model with the literal legacy vegetation convention is KE = 29−20.88 exp(−0.05I)(1−0.0081V). Its cover factor applies only to the subtracted term, so cover increases this energy. That counter-intuitive precedence is deliberately retained. An explicit alternative applies cover to the whole expression; it changes the scientific configuration.

The uncovered logarithmic energy–intensity relationship belongs to the Wischmeier–Smith formulation (Wischmeier and Smith, 1958); SYRUP uses MAHLERAN's stated coefficients and zero lower bound, with no high-intensity cap applied. The uncovered exponential expression is the Brown–Foster relationship, 0.29[1−0.72 exp(−0.05I)] MJ ha⁻¹ mm⁻¹ (Brown and Foster, 1987), converted by a factor of 100 to the units used here. The MAHLERAN source comment refers this expression to Verstraeten et al.; the API name `verstraeten_exp` follows that comment. The uncovered functional form is attributed here to Brown and Foster (1987), independently of that legacy label. The canopy-energy motivation is Wainwright et al. (1999), as cited by MAHLERAN; the linear cover factor and the literal exponential precedence are properties of the implemented parameterization. In particular, Brown and Foster do not justify the cover-induced energy increase.

The rain–slope power-law basis is Quansah's (1981) splash-detachment and transport experiments. Equation (7) is MAHLERAN's class-specific adaptation of that basis, including its reference scaling and factor two; the exponential reduction with surface-water depth has an experimental basis in Torri et al. (1987). MAHLERAN's source points to Parsons et al. (2004) for the attenuation parameter convention. The exact α values and centimetre-depth evaluation are therefore specified here from the source, rather than inferred from a general citation. For class k, the empirical detached mass per area over the reference interval is

$$
Xₖ = (aₖ/1200)(1200 KE r_mm)ᵇᵏ(100s)ᶜᵏ,
e_r,k = [2Xₖ/(ρ_p t_ref)] exp(−αₖ · 100h),
P_r,k = e_r,k Aρ_pΔt.                                            (7)
$$

Here aₖ, bₖ and cₖ are the authored rain parameters, αₖ is the attenuation per centimetre of water, and e_r is a solid-depth rate in m/s. The factor two reflects the legacy combination of up- and downslope experimental data. t_ref is 1 s. Class 2 alone is capped at F₂ h_s,₂/t_ref before conversion to mass; absent classes request zero. The literal default does not otherwise multiply rain pickup by class fraction. A nearly depleted class can therefore retain a large demand, while MAPLE limits actual removal. Fraction-weighted rain pickup is an explicit alternative. Gravel feedback is neutral in the implemented legacy convention.

The reference-time rate is important: a 0.25 s step requests one quarter of a 1 s demand at unchanged conditions. Literal legacy detachment divides by the current Δt and later multiplies by Δt, effectively imposing a fixed depth per numerical step. That timestep dependence is not copied into the conservative formulation.

### 5.3 Flow pickup

The logarithmic probability expression in equation (8) is the analytical log-normal-velocity pickup approximation of Wu and Lin (2002, equation 7), evaluated with lift coefficient C_L=0.25. The shear variable θ is a dimensionless submerged-weight stress; multiplying probability by h_z, the class fraction and the reference-time rate is MAHLERAN's detachment parameterization, with the explicit time normalization described here (MAHLERAN 1.2.3 source; SYRUP, 2026).

Let σ = (ρ_p−ρ_w)/ρ_w and θₖ = u*²/(σgDₖ). For θ>0 define b = ln[0.049/(0.25θ)]. The pickup probability and depth rate are

$$
pₖ = 1/2 − (1/2) sign(b) √{1 − exp[−(2/π)(b/0.702)²]},
e_f,k = min(pₖ h_z Fₖ, Fₖ h_s,k)/t_ref,
P_f,k = e_f,k Aρ_pΔt.                                            (8)
$$

At θ=0 the probability is zero; at θ=0.196 its continuous value is 0.5. h_z is the empirical detachment coefficient, not active-layer thickness. Its Plot1 value is 1.52×10⁻⁶ mm = 1.52×10⁻⁹ m. Requested pickup is P_r+P_f where the regime permits each contribution. This request enters MAPLE's actual availability and supply-limited transaction; it is not already eroded sediment.

## 6. Transport distance and virtual velocity

Transport is controlled by two quantities: a virtual sediment speed v_s (m/s) and an exponential mean travel distance L (m). Keeping both preserves an arrival-time scale and a deposition-distance scale. Over a traveled distance ℓ, a packet retains exp(−ℓ/L) of its mass. The lost fraction deposits where that distance is traversed. No material deposits downstream before it arrives there.

The separation of transport distance from travel rate follows Wainwright et al. (2008). The empirical ancestors differ by regime: MAHLERAN associates diffuse-flow speed and distance with the experiments of Parsons et al. (1998), with the provenance qualification below; the concentrated-flow distance is attributed in MAHLERAN to Hassan et al. (1991, equation 2b), while the virtual-rate regression is attributed to Hassan et al. (1992, equation 5). Those Hassan studies concern gravel-bed channels: their use for hillslope size classes is an extrapolation, not an independent hillslope calibration. The critical stream-power/density scaling is adapted from Bagnold (1980).

The following empirical expressions must use the stated units. D is particle diameter in metres unless labeled otherwise; m_g is particle mass in grams, ρ_g = ρ_p/1000, and Δρ = ρ_p−1000.

| Regime | Distance L and sediment speed |
| --- | --- |
| Diffuse | E = max(11.9+8.73 log₁₀I,0) r_mm; m_g = ρ_g 10⁶(4π/3)(D/2)³. L = 0.05 E¹·⁸⁵ ω⁰·⁴⁸¹ m_g⁻⁰·⁴²⁵. v_s = min[u, (0.01/60)·0.525 E²·³⁵ ω⁰·⁹⁸¹/m_g]. |
| Concentrated | ω₀ = max[4.554×10⁻³(Δρ D₅₀)¹·⁵ log₁₀(12 h_log/D₅₀),0]. With W=ω−ω₀>0, L=min[30, 0.693·2.85×10⁻³ W¹·³¹ D⁻⁰·⁹⁴]; v_s=min[u,(1.92×10⁻²/3600)W¹·⁰¹]. If W≤0, settle. |
| Suspended | L = 0.693·727.51805244 exp[min(0.007331976 ω,100)] exp(−6.12683698 D_mm)(Δρ/1650)⁻⁰·⁵; v_s=u. |

These are the coefficients and units actually used by MAHLERAN, carried into SYRUP. The diffuse speed is the relationship that MAHLERAN attributes to Parsons et al. (1998) as a median virtual velocity; SYRUP uses it as the sediment speed after unit conversion. The implemented diffuse distance is a MAHLERAN empirical fit. Its adjacent source comment describes a reanalysis of the Parsons data but quotes different coefficients and exponents. That comment therefore does not establish the derivation of the implemented distance coefficients, which are specified from the code rather than claimed as an independently verified published regression. The suspended-distance coefficients are MAHLERAN's empirical fit to suspension-trajectory calculations: `suspended_transport.for` identifies Anderson (1987) as the underlying trajectory-model basis and Bagnold (1980) for density scaling. Anderson's original application was aeolian; SYRUP evaluates the resulting MAHLERAN regression and does not run that stochastic trajectory model. The exponential cap, 30 m cap and literal 0.693 treatment are implementation conventions, not universal physical constants.

The diffuse energy expression always uses the logarithmic rain-energy law without vegetation, even when pickup uses exponential KE. This is intentional legacy behavior. In the literal concentrated threshold, h_log = 1000h while D₅₀ remains metres. This mixes units in the logarithm; the `si_m` alternative uses h_log=h. The default literal distance convention multiplies concentrated and suspended formula distances by the literal 0.693, then treats the result as the exponential mean. This is how the legacy code uses its quantity labeled median; do not silently substitute ln2 or convert it a second time. The explicit `formula_mean` option removes that 0.693 multiplication before the concentrated cap.

At Re≥2500, suspension is selected per class. Settling speed is σgD²/(18ν) for D<10⁻⁴ m and 1.1√(σgD) otherwise. The literal dimensionless diameter is D* = D[(σ−1)g/ν²]¹ᐟ³, despite σ already being relative excess density. A class is suspended when u* ≥ 4w_s/D* for D*≤10, or u*≥0.4w_s otherwise. The `van_rijn` option uses σ rather than σ−1 in D*. These alternatives must be recorded as model choices, not presumed corrections.

The suspension criterion and dimensionless grain-size framework originate with van Rijn (1984, Part II). The piecewise settling formula and the extra subtraction in the default D* are the specific reference-code choices; the latter is not attributed to van Rijn's published definition. Reproducing the named criterion therefore still requires the explicitly selected density convention.

Where a transport law is absent but the cell remains wet, memory speed decays as v_old exp(−Δt/τ), where τ=−t_ref/ln0.9 ≈9.49 s. The implemented evaluation is v_old·exp[ln(0.9)·Δt/t_ref], preserving the source's scalar operation order. The distance hazard is zero there. This reproduces the legacy 0.9-per-second memory without making it depend on the numerical step. Memory speed is not capped again at a slowing water speed. Dry cells, explicit terminal cells and no-capacity regimes settle their mobile mass through deposition requests, with sediment speed set to zero. No capacity includes a diffuse class with nonpositive logarithmic rain-energy flux E, even if rain is positive; this occurs at very small intensities around 0.043 mm/h. A law also requires a positive L. A transport Courant check is therefore needed separately from the water check.

The velocity-memory multiplier and settlement branches are source-specific modelling choices (MAHLERAN 1.2.3 source; SYRUP, 2026), with a continuous-time rescaling introduced in SYRUP. They are not additional experimentally established distance laws.

## 7. Conservative characteristic transport and bed exchange

### 7.1 Travel within a cell

In the default conservative transport, each cell and class has B position bins, default 32. A packet position x lies between zero at the upstream face and Δx at the downstream face. Actual newly detached mass is inserted at x=0 in the first transport substep only. Speeds and inverse distances λ_d=1/L are frozen during the physical step. Internal equal substeps enforce v_s δt/Δx≤0.5; if the allowed substep count is insufficient, the entire coupled attempt is rejected and Δt is reduced.

The directed event starts with n_sub=max[1,ceil(v_max Δt/(Δx C))], where v_max is the domain-wide maximum sediment speed and C is the selected sediment Courant maximum, default 0.5. A recoverable transport-operator refusal doubles this count and retries the same transport. Only after exceeding the configured cap, default 64 in the directed event, does it reject the physical attempt and halve Δt. The pond event defaults to a cap of 1024 and takes its maximum only over cells with outward water flow.

A packet travels v_sδt until it reaches a face. Its survival over distance ℓ is exp(−λ_dℓ); deposition is computed as −m expm1(−λ_dℓ). The time to the face is (Δx−x)/v_s. A crossing survivor goes to the actual receiver, or becomes export at an outlet. On an interior arrival it advances for the remaining substep time using the receiver's speed and hazard. A settling receiver deposits it. The Courant bound guarantees no second crossing during that substep. Position follows the current outflow direction; a hydraulic reroute preserves its scalar value while steering its interpretation toward the new receiver.

### 7.2 Bounded merging

Equation (9) and the bounded position-bin representation are SYRUP numerical constructions (`characteristic_transport.py`, pinned SYRUP source). Their transmission-preservation property follows directly from the stated exponential survival law. A citation to MAHLERAN's conceptual framework does not make this merging scheme a published MAHLERAN algorithm.

Packets ending in the same destination cell, class and position bin are merged using that destination cell's hazard. The bin is min[floor((x/Δx)B),B−1], evaluated with division before multiplication as written. Their total mass is conserved. Their representative position is

$$
x_rep = L ln[(Σⱼ mⱼ exp(xⱼ/L))/(Σⱼ mⱼ)]  when 1/L>0;
x_rep = (Σⱼ mⱼxⱼ)/(Σⱼ mⱼ)                 when 1/L=0.             (9)
$$

This logarithmic mean preserves eventual transmission to the next face under the current local distance law. It approximates the timing of merged constituents and their later fate if hydraulics change. Therefore bin refinement is a scientific sensitivity study, not just a performance setting. Use stable shifted exponential sums: for (x_max−x_min)/L≤0.5, use expm1/log1p around x_max; otherwise use a positive log-sum-exp shifted by the largest ln m+x/L. Only roundoff containment inside the constituent position range is applied. Ordinary arithmetic averaging at positive hazard would change transmitted mass.

Dense phase storage keeps fractions and positions for all cells/classes/bins. CSR storage retains nonempty rows/bins with an explicit capacity and the same transport model. Fractions partition the authoritative mobile pool; they never authorize a hidden mass correction. After native deposit/export, a predicted versus actual mobile discrepancy must pass the declared roundoff bound. Exactly empty actual pools get canonical empty phase. A positive roundoff remnant remains actual mass, with a counted canonical phase if needed; it is not deleted.

### 7.3 The transaction and alternative upwind model

One accepted method-5 physical step executes, in order: rain/infiltration and water routing; current-bed wet-law evaluation; native supply-limited pickup; characteristic transport of old mobile mass plus actual pickup; native deposition and export; phase reconciliation; native bed accounting and any net-elevation-triggered hydraulic refresh; then cumulative diagnostics. Dense transactions may use separate native pickup/deposit calls; the resident-window paired path places pickup, transport callback and deposit within one guarded native transaction, including its allocating fallback. Candidate state is adopted only after all physical and accounting checks pass.

The lateral operator reports an intermediate pool containing the material remaining mobile plus the requested deposition and export. Native MAPLE removes those requests once. Internal face transfer cannot be treated as an external sediment source. Actual pickup, not demand, is the source for transport. Gross erosion and gross deposition are recorded independently even when they occur in the same cell and class and their net elevation effect cancels.

An explicitly selected upwind comparison treats each cell/class as a well-mixed pool. It combines local exponential deposition with conservative advection under a first-order transport discretization and symmetric half-reaction/full-advection/half-reaction splitting (Strang, 1968). That pool model does not have the characteristic model's face-to-face exponential transmission for short L: the well-mixed cell residence changes it toward L/(L+Δx). It is retained for comparison, not silently substituted for characteristic transport. Likewise, a legacy source-walk replay has different supply, distance memory and mobile accounting.

## 8. Pond filling, overflow and optional direct splash

### 8.1 Local-inertial water movement

The pond API connects every active D4 neighbor pair with a signed face, allowing pressure-driven reversal on flats and within depressions. It retains local acceleration and water-surface pressure gradient, drops advective acceleration, and uses Darcy–Weisbach friction. Thus it is a local-inertial approximation, not full shallow-water dynamics. Define η=z+h and face depth h_f=max[max(η_A,η_B)−max(z_A,z_B),0] using post-column depths. Dry faces carry zero flux. For a face between west/south A and east/north B:

The local-inertial approximation and face-depth construction follow the approach of Bates et al. (2010). SYRUP uses the Darcy–Weisbach friction slope described by Kirstetter et al. (2016, equation 10), rather than the Manning resistance in Bates et al. The implicit quadratic time treatment, scalar normal-face resistance, normal-flow outlets and rejection rules below are SYRUP adaptations; equation (10) is not presented as an unchanged solver from either paper.

$$
q* = q_old − gh_f Δt(η_B−η_A)/Δx,
α = Δt f_f/(8h_f²),       q_new + α|q_new|q_new = q*,
h_new = h_c − (Δt/Δx)[q_e−q_w+q_n−q_s].                          (10)
$$

The pond default solves this implicit quadratic friction equation with a stable signed root, equivalent mathematically to q_new=sign(q*)·2|q*|/[1+√(1+4α|q*|)]. The implementation avoids overflow and underflow in that expression. f_f is the arithmetic mean of adjacent cell friction. Each face uses its own normal speed for friction, neglecting tangential coupling. The standalone local-inertial experiment defaults instead to lagged friction, q_new=q*/[1+α|q_old|]; the pond default deliberately changes this time discretization to damp the first wetting impulse. Selecting an explicit default HydraulicControl can restore lagged friction and changes the model configuration.

The same signed face volume ΔtΔx q_new enters both neighboring continuity balances. Interior holes and closed faces transmit nothing. Exterior outlets must be explicitly declared and have a genuine positive bed drop to the ring. There q_out=√(8g s_b/f)h³ᐟ² outward only, with s_b=(z_cell−z_ring)/Δx. Zero-drop, uphill, imposed-stage/backwater and external inflow boundaries are refused. No artificial minimum slope is inserted.

The gravity-wave CFL condition is Δt√(2g h_f,max)/Δx≤0.5 by default. A negative updated depth or CFL failure rejects the whole attempt. The donor limiter is the default of the local-inertial pond control and is described in Section 8.4 (earlier editions refused it in the pond API; that text is historical). Face Froude numbers are reported rather than clipped. Local-inertial accuracy is limited when advective acceleration is important (de Almeida and Bates, 2013); reporting a stable calculation is not proof of physical accuracy at high Froude number. Their analysis motivates this qualification and does not itself validate SYRUP's Darcy-friction implementation.

### 8.2 Depressions, erosion speed and multi-face transport

A host-side minimax path calculation finds each cell's escape elevation: among all active D4 paths to a declared outlet, take the minimum of the maximum bed elevation along a path. It uses a priority queue with ties broken by level and flat cell index. Closed components have infinite escape level and require explicit permission. This escape surface diagnoses retained pond storage and event completion. It does not turn the hydraulic connections on or off: actual water head and face lip determine flow, so overflow can emerge dynamically.

The escape calculation is a minimax adaptation of Dijkstra's (1959) label-setting graph algorithm: the path-combination operation is maximum elevation, not additive distance (`pond_network.py`, pinned SYRUP source). It is a topographic diagnostic, not a substitute for the momentum and continuity equations.

For erosion, the pond model uses outward-water-volume-weighted absolute face speed, not face-averaged flux divided by an almost dry cell's end depth. Let O_d be the positive outgoing volume on face d and u_d the stage-consistent face speed. Cell speed is ΣO_d|u_d|/ΣO_d, zero if there is no outward flow. The default friction slope is s_f=f u²/(8gh) at h>0, zero otherwise. The wet law uses this for shear and stream power, giving u*=√(f/8)u and ω=ρ_w f u³/8. The raindrop law and splash directions still use the held topographic slope. A flat bed can therefore have shear-driven transport while its slope-dependent raindrop detachment is zero.

Characteristic transport is generalized by dividing each face-crossing survivor among positive outflow faces in proportion to their actual step water volumes. Ratios are normalized after scaling to avoid overflow. A cell with no outward water flux has no advective progress and no distance-hazard deposition, retaining its phase and mobile material unless the shared physics explicitly marks it to settle. Scalar progress x remains a face-to-face approximation if flow turns; water-volume weights are frozen across transport substeps. A wet nonmoving cell is not automatically a method-5 terminal sink: wet low-Reynolds rain-free pools can retain sediment, while the shared dry/no-capacity settlement mask is still honored. Event-end sediment disposition is explicit.

### 8.3 Direct dry-cell splash

An exponential splash-distance kernel has experimental and modelling precedent in Savat and Poesen (1981). The four rays, slope weights and coefficient 2.42 used here are the actual MAHLERAN `splash_transport.for` parameterization; the source records an empirical adjustment of the slope coefficient. They are not attributed as an exact equation from Savat and Poesen. SYRUP's closed/open boundary tails and supply-limited accounting are explicit conservative adaptations (SYRUP, 2026).

Optional splash is evaluated only where post-hydraulic depth is exactly zero and rain is positive. The same raindrop pickup law is evaluated at h=0, then capped by genuine native supply. Wet and dry pickup do not overlap. Splash redistribution is instantaneous; it is not assigned an airborne cohort or a water-advection speed. It precedes the wet transaction, whose demand was evaluated from step-start holdings, so actual supply still decides both exchanges.

For each class, the user supplies an inverse splash distance β≥0; no calibrated default is invented. With G=exp(−βΔx), actual source pickup P deposits P(1−G) locally. At the nth cell along ray d it deposits P w_d Gⁿ(1−G). Two cross-slope weights are 0.25 each; downslope weight is 0.5[1−0.5 exp(−2.42s)] and upslope weight is 0.5 minus that value. Flat cells have four weights of 0.25. The remaining tail after m reachable cells is P w_d Gᵐ⁺¹. An explicitly open exterior face exports that tail; a closed edge or first inactive obstruction deposits it at the last active cell. Nothing jumps a masked hole. Infinite tails are evaluated through exact recurrences, not truncated by distance or tiny-mass cutoffs. The legacy edge extra-deposition behavior is not reproduced because it can add mass.

### 8.4 Selectable hydraulic options and defaults (2026-12-03)

The Pond event offers three surface-water steps. Their defaults and mutual exclusions are part of the method, not a convenience layer.

**Local inertial** (Section 8.1) takes `cfl_max` in (0, 0.5], a `friction_treatment` (the Pond default is the implicit quadratic Darcy–Weisbach update; the older lagged update is selectable), a positivity `limiter` and a q-centred momentum weight θ. The limiter is **`donor` by default**. Each cell's total outflow is limited to its available water by one factor φ = min(1, available/outflow)(1 − 16ε), applied once to every face leaving that donor cell, so both ends of a face still see the same signed volume and the limited flux becomes the stored momentum state. The removed outflow is a transfer that did not happen (no water is created or removed), and the number of limited cells and the removed volume are reported. It is a documented change of the dynamics, and the CFL bound and all other rejections stay in force; the conservation identities of Section 10.2 are unchanged. `"off"` selects the historical operator, where positivity is secured by rejecting the attempt and halving the step. The default is method-aware: the explicit kinematic candidate of Section 4.3 resolves an omitted limiter to `off` and refuses an explicit `donor`. The weight θ defaults to 1.0 (plain control); values from 0.7 to 1.0 select the q-centred old-time momentum weighting of de Almeida et al. (2012, Section 3.3), whose Darcy–Weisbach friction and own-flux substitution at non-interior neighbours are SYRUP adaptations rather than quotations of that paper.

**Method 5** replaces only the hydraulic step by the literal MAHLERAN directed D4 step (Section 4.2). Its options are the Courant bound (default 1.0), the bisection iteration count (default 40) and the root tolerance (default 10⁻¹¹ m). It has its own positivity treatment, and a limiter, friction treatment or weight is not an option.

**Implicit pressure** couples the next water level and the flux implicitly (new-flux quadratic friction, red/black coordinate sweeps; options `cfl_max`, `max_sweeps`, `max_scalar_iterations`). The volume-law idea follows Casulli (2009); the nonlinear red/black solve is a distinct implementation, and the finite-termination results for related fixed piecewise-linear systems do not cover it. It accepts only the implicit quadratic friction and no donor limiter, because a post-solve limiter would invalidate the solved equations.

*Unsupported combinations are refused, not converted.* Native Windowed bed storage with a floating (layered) vertical is qualified for the donor limiter on the Dense bed only; the Windowed case raises a typed error that names the explicit alternative `limiter="off"`. The identity of the resolved limiter enters configuration digests, memory estimates and checkpoints, so a default run and an explicit `donor` run are the same identity and an explicit `off` run is a different, recorded one. No friction law, CFL bound, tolerance, completion rule or kernel changed with the default.

*Evidence and limits.* The options were qualified in separate bounded tasks (donor limiter, damping, Method 5, implicit pressure, CUDA and layered extensions; Section 12.4 and the records in `docs/pond_*`). Two distinct comparisons are summarized in `docs/pond_comparison_results.md`. (a) Method 5 against the corrected MAHLERAN Fortran on the supplied 5400 s Plot 1 storm: with the Fortran clock matched, cumulative runoff −0.378 % and peak discharge −0.019 % (native clock −0.388 % and −0.027 %); the coupled sediment export was 13.760 g against 9.011 g for the legacy transport, which are different models and not an equivalence. (b) A separate synthetic one-hour 60.96 mm/h storm, not the Fortran comparison: implicit pressure changed sediment export by +0.02159 % against the weight-0.99 local-inertial control and Method 5 by +64.42 %, and the weight 1.0 against 0.99 changed it by only +0.03067 %, so no causal inference about damping is drawn. Agreement of an option with its cited source is not claimed beyond those records, and local-inertial accuracy at high Froude number remains limited (Section 8.1).

### 8.5 The parameter-file command

`maple-syrup-pond --config run.yaml` (equivalently `python -m maple_syrup.pond_experiment`) builds the actual `PondEvent` on a verified Plot 1-schema case produced by `maple-syrup-plot1-import`. It uses the case's own bucket column parameters, rainfall, sediment physics, legacy ring elevation and outlet faces, and the evolving MAPLE bed. A strict YAML file (safe loader, duplicate and unknown keys refused, finite numbers, solver-specific keys) selects the solver and its options, the backend (`numpy`, `numba` or `cuda`, never downgraded), the time step bounds, a run-wide accepted-step budget, the completion mode, checkpoints and outputs. The file is validated before any case is read or any output is created, and the output directory must be new.

Completion is reported honestly. Mode `none` runs to a horizon and records `horizon_only`. Mode `finalize` requires rain off, a continuous quiet hold, terminal settlement and the explicit dry reset (Section 10.3). Mode `retain_water` is the continuous-soil completion. Any resource stop is `incomplete` with its reason and the last accepted state, and a change of the SYRUP or MAPLE source during the run is a failure. Checkpoints use the existing pond checkpoint codec; the identity binds the verified case artifacts, forcing, both source digests and the effective options, while the raw file hash, output path and horizon are provenance only.

*Declared interface gap.* The vertical is the case's bucket column on the Dense bed. The floating/layered soil vertical, native Windowed storage and other case families are Python-API features that this file format cannot yet express (the layered, donor and sediment GPU path is verified separately by a native four-face control, not through the command). The subprocess tests of this edition (author CPU runs and Root's independent CPU and GPU0 runs) ran short horizons of each solver, compared the default-donor run bitwise with an explicit-donor run and a hand-assembled native event, completed `finalize` and `retain_water` on a dry genuine case with the original quiet gates, and resumed from periodic, final and last-accepted checkpoints (continuing from their own clock); they are bounded short-horizon evidence, not storm-scale or performance evidence. An optional `rainfall` section selects the case forcing (default), a constant descriptor or a legacy file through the actual rainfall constructors. Output and checkpoint paths inside the case, the recipe, the MAHLERAN input or the imported SYRUP and MAPLE source trees are refused before anything is created, and a source change (or unreadable source) during preparation, the run or the final read is a failure.

## 9. Evolving topography, accounting and persistence

The net-elevation trigger, exact storage journals and the separation of bed accounting from hydraulic refresh are project-specific coupling and numerical policies (MAPLE, 2026; SYRUP, 2026, pinned sources). The 0.00075 m trigger is a configured MAPLE criterion, not a literature-derived erosion threshold.

Sediment exchange occurs every accepted physical step. Bed accounting commits, hydraulic geometry refresh and disk publication have separate purposes. A geometry refresh is triggered only by

$$
max_active |z_current − z_last_hydraulic_build| ≥ δz,     δz=0.00075 m.       (11)
$$

Changes are signed per cell before the absolute maximum. Erosion and deposition in the same cell can cancel; changes in different cells cannot. Slow net displacement accumulates relative to the last actual build. Time, report cadence, checkpointing, gross turnover and ordinary or forced accounting commits do not trigger hydraulic refresh. Threshold crossing forces a genuine authoritative bed commit before a new validated geometry is adopted.

Method 5 rebuilds receivers, slopes and conveyance from the new physical bed; it retains water depth and recomputes discharge consistently with the new geometry. The pond model refreshes bed face geometry and escape levels while carrying h, soil, signed face momentum, phase and mobile mass unchanged. The external terrain ring, mask and outlet identities remain fixed. An invalid new outlet or other graph failure rejects adoption rather than partially updating the caller. Stored routing source must survive restart; replacing it with the latest committed terrain would incorrectly reset accumulated displacement.

Native accounting records actual gross bed exchange and internal active/voxel movement without counting the latter as external erosion. Deep-store publication preserves exact changed values and referenced versions. Reaching a carried-journal cap can cause publication of the accepted prior state and one retry at the same physical Δt; this is not a physical step or a reason to reroute. An exchange too large for an empty journal fails at the configured cap. Capacity failure is not permission to increase a limit silently.

## 10. Stepping, conservation and event completion

### 10.1 Numerical ordering and failure

Time planning preserves rainfall knots, reporting boundaries and requested endpoints. The method-5 driver partitions intervals into equal planned steps no larger than the configured maximum. Only defined recoverable hydraulic/transport failures halve the full attempt, starting from the unchanged accepted state. The pond driver additionally retains its adaptive step cap. Rejected attempts do not add rain, drainage, deposition, export, time or diagnostic rows. A report may constrain the partition; it is not merely a sampling operation in every driver. For strict reproduction preserve all numerical controls, including report cadence.

Sediment substeps use frozen hydraulic/law fields from one physical attempt. CPU arrays and Numba kernels, or CuPy arrays and CUDA kernels, implement the selected model. Different root solvers, reduction orders and GPU rounding can cause small differences that propagate into switching and routing. Same-source, same-backend restart equivalence is tested separately from cross-backend physical agreement. There is no universal bitwise CPU/GPU claim.

### 10.2 Conservation identities and tolerances

With no external sediment input, the event must satisfy for each class

$$
B_final,k + M_final,k + E_k = B_initial,k + M_initial,k,             (12)
$$

where B includes active plus buried mass and E is integrated boundary export. Pickup/deposition cancel internally. Water balance before reset is

$$
V_surface + V_soil + V_drain + V_export = V_initial + V_rain.         (13)
$$

Saturation return is an internal soil-to-surface transfer. After reset the separately recorded removed water is added to the left side. Export is obtained from accepted face-volume or sediment-export transactions, never by integrating an unrelated sampled endpoint diagnostic.

Roundoff bounds follow native MAPLE policy and the actual operands. Its summation helper uses 4 n ε times the stated mass scale, with ε the FP64 machine epsilon, while local comparisons use their own 16ε operand-scaled bound. Each operator declares its operation count; reservoir and water helpers account for the relevant reductions. A configured physical mass resolution, default 10⁻¹⁰ kg, classifies genuine unresolved transfer residuals and stopping significance; it is not a blanket conservation tolerance. Unplaced mass stays in its source and residuals are reported. No negative mobile pool, failed budget or tiny inventory is erased to make a result pass.

### 10.3 Flow cessation and the dry-again assumption

The quiet-period policy, final deposition of residual load and dry-again reset below are explicit SYRUP event-boundary assumptions (SYRUP, 2026). They do not derive from an evapotranspiration or soil-drying law and should be stated as assumptions in any application.

The default complete method-5 event requires rainfall to have ended, then a continuous accepted quiet period of 60 s with maximum depth ≤10⁻⁸ m, surface volume ≤10⁻⁶ m³, maximum unit discharge ≤10⁻¹⁰ m²/s, outlet discharge ≤10⁻⁹ m³/s, and per-cell/class mobile mass below the configured physical significance. An explicit terminal-storage policy excludes recognized terminal-cell water only from depth/volume gates; it remains in all balances. An explicit flow-end-settlement policy allows remaining finite mobile load to be deposited after all hydraulic quiet gates hold, rather than waiting for mobile significance.

Pond completion instead judges moving/excess water above escape level, zero for explicitly closed components, while retaining all actual stored water in accounting. It also requires bounded depth change across the quiet interval: the sum of per-step maxima is limited, not just the difference between endpoints. Discharge and mobile gates remain. Below-crest pond water can survive until the explicitly accounted reset; over-crest water cannot be mislabeled terminal merely because it is in a depression.

Finalization rechecks the policy, deposits remaining mobile mass through genuine MAPLE transactions, requires no remaining load, commits the bed, audits water and class balance, then resets surface and retained soil water to zero with a reported external removal. This represents assumed inter-event drying, not evapotranspiration physics. Antecedent water for another event must be specified deliberately. A maximum end time or resource limit is a guard, not physical completion: it must return/preserve an incomplete state rather than manufacture a dry handoff. The pond finalization and directed event finalization use different quiet definitions and should not share an unlabeled completion threshold.

## 11. Initial conditions, exclusions and interpretation

The corrected Plot1 case uses the 60×20 interior of a 62×22 legacy raster at 0.5 m. It uses the six distinct supplied grain maps, correcting the root XML's repeated single-map assignments. Their sums are normalized only for roundoff within 10⁻⁶. Let φ_pav be pavement as an ordinary fraction (percent/100), distinct from p in equation (2). Where φ_pav>0 and gravel fraction is nonzero, the legacy pavement rule rescales coarse classes 5–6 to total φ_pav and fine classes 1–4 to 1−φ_pav. At exactly zero pavement, mapped fractions remain unchanged. Undefined rescaling is refused. Input rasters, rainfall, XML, transformations, derived fields and compiled artifacts are hashed.

The bed uses 0.1 m voxels, 0.002 m active layer, 1250 kg/m³ bulk density, at least 0.3 m fill beneath the lowest cell and 0.2 m headroom above the highest initial surface. A documented constant datum offset makes this a finite nonnegative MAPLE column; it must be removed consistently in absolute-elevation comparisons. Soil thickness is separately 0.3 m. Plot1 initial retained water is 0.075 m, θ₀=0.25, θ_s≈0.39 from its map, ψ=0.0466 m, K_sat=2.5×10⁻⁷ m/s, drainage coefficient 0.05 and friction 21.45. These are case choices, not universal defaults for RFID or Chastre.

For the surface-erosion formulation of Sections 1 to 12 (the layered subsurface formulation of Section 13 differs and keeps its own limits), the model does not provide dynamic vegetation, nutrients, full storm ET, lateral groundwater, channel bank mechanics, general backwater boundaries or simultaneous wind and water. Directed terminal sinks have no spill. The pond formulation supplies spill but omits advective inertia and sediment concentration-driven changes to hydraulics. Its multi-face progress is scalar and its water-volume split is frozen within the step. Splash requires user-provided class inverse distances. Grain laws are inherited empirical relationships, including documented unit and precedence quirks; conservation does not independently validate their magnitude or calibration.

Matched Fortran benchmarks require the same forcing, conductivity, composition, geometry, masks, splash setting and fixed/evolving terrain choice. SYRUP's initial benchmark freezes elevation and routing and disables direct splash in the isolated reference, while retaining rain-assisted wet pickup. A reported water surplus in the Fortran recession is a reference limitation, not a target to copy. Full catchment and CPU/GPU acceptance remain case- and source-specific.

## 12. Reconstruction and validation specification

A separate implementation should target equations (1)–(13), the branch ordering and conventions above, then verify a ladder of cases. The journal description defines the physical/numerical model; the following concise appendices identify the additional numerical choices and exact source needed for same-results work. Exact floating-point reproduction requires the pinned source, inputs, backend and controls, rather than a claim that every independently reordered algebraic expression is bitwise identical.

### 12.1 Required algorithm, one method-5 step

1. Begin with the accepted physical state and held graph/source. Split before the next forcing knot or planned boundary; choose the trial Δt.
2. Integrate local rain and execute equation (4) on the old surface and soil arrays. Select old routing flux using complete/no-run-on/partial-run-on precedence.
3. Execute equation (6) in donor-first order. Check admissibility, constitutive residual, cell and domain water balance. Preserve both accepted storage depth and the root's flow velocity.
4. Evaluate current active-layer fractions, median, regimes, equations (7)–(8), selected transport distances and velocity memory using the post-routing depth and new water velocity. Do not reuse frozen initial composition in conservative runs.
5. Ask MAPLE to remove the demand under native availability and active-holdings limits. Replenish once from contiguous subactive material. Obtain actual pickup.
6. Add actual pickup at upstream-face phase zero and transport with the selected number of substeps. Use the local receiver's speed/hazard after each crossing, the specified bin merge and explicit boundary export.
7. Apply deposition and export requests through the same native transaction semantics. Update availability and ledger; reconcile phase to actual mobile mass within the declared rounding bound.
8. Measure equation (11) before ordinary accounting decisions. Commit for accounting when required, but rebuild hydraulic geometry only on that net gate. Retain actual sediment exchange even when hydraulics are held.
9. Publish only a fully validated candidate. Add accepted water/sediment ledgers, counters and quiet history once. On a recoverable refusal return to step 1 from the untouched original accepted state with smaller Δt.

For pond flow replace steps 2–3 by equations (4) and (10), use volume-weighted erosion speed and friction slopes, perform optional dry splash before the wet transaction, use multi-face weights, retain wet suspension and apply the pond-specific quiet rule. Do not mix the method-5 terminal-pit settlement rule into that event.

### 12.2 Literal Plot1 empirical constants

| Class | D (mm) | a | b | c | α (cm⁻¹) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.0625 | 4.25e−5 | 1.2 | 0.23 | 2.72 |
| 2 | 0.14365 | 8.07e−4 | 1.08 | 0.21 | 1.61 |
| 3 | 0.375 | 5.1e−4 | 0.79 | 0.11 | 0.92 |
| 4 | 1.25 | 8.07e−4 | 0.75 | 1.06 | 0.85 |
| 5 | 7 | 8.07e−5 | 0.75 | 0.1 | 0.75 |
| 6 | 24 | 8.49e−6 | 0.5 | 0.1 | 0.30 |

All six legacy h_s values are 1000 mm. Particle density is 2.65 g/cm³, h_z=1.52e−6 mm, t_ref=1 s, g=9.81 m/s² and ν=1.003e−6 m²/s. The default kinetic-energy model is `verstraeten_exp`. Default convention strings are `legacy_literal` for KE vegetation and distance, `legacy_sigma_minus_one` for D*, `legacy_mm` for the Bagnold logarithm, and `legacy_none` for raindrop composition scaling. These API conventions are not all independently exposed by every CLI.

### 12.3 Numerical decisions that must be preserved

| Decision | Required specification |
| --- | --- |
| Precision and array ordering | FP64; south-first cells, east-positive x faces and north-positive y faces; class order fine to coarse |
| Method-5 graph | Strict N/E/S/W lower-neighbor choice; legacy edge-slope order; donor sum S/W/N/E; active export flags and ring values retained |
| Root and flux | Bisection lower endpoint by default; 40 iterations, root tolerance 1e−11 m; conservative storage identity; record any Newton selection and iteration budget |
| Source timing | Interval-ending records (Tₖ₋₁,Tₖ]; a step starting at Tₖ explicitly uses the following interval's rate; capture override only when requested |
| Sediment timing | Post-routing depth/new water velocity in conservative event; actual pickup inserted once; L and speed local and frozen during substeps |
| Phase | B=32 by default; 1–128 permitted; Courant≤0.5; stable equation (9); fractions track native mass, no tiny-mass deletion |
| Geometry | Default net threshold 0.00075 m with ≥; routing source changes only on real rebuild; ordinary commit/publication does not reroute |
| Pond | Implicit quadratic friction by default, limiter off; friction-based shear/power slopes; actual signed face volumes; no-outflow blocks travel; wet suspension retained |
| Completion | Physical quiet gates separate from roundoff bounds; no automatic completion at time cap; explicit mobile disposition and water-reset ledger |
| Storage/restart | One native inventory; keep immutable external stores and exact source identity; same backend/configuration and full adaptive/quiet/phase/routing state |

### 12.4 Source map for a reproducing developer

All following paths are within the pinned SYRUP repository unless prefixed MAPLE. They are a reproducibility index rather than additional hidden physics.

| Topic | Authoritative implementation |
| --- | --- |
| Inputs and transformations | `cases/plot1/recipe.yaml`; `case_import.py`; `rfid_case.py`; `chastre_case.py` |
| Rain and soil water | `rainfall.py`; `infiltration.py`; case parameter builders in `column_experiment.py` and case-specific modules |
| Directed water | `routing.py`, `routing_numba.py`, `routing_newton.py`, `storm.py`; compiled equivalents in `hydrology_numba.py` and `hydrology_cuda.py` |
| Empirical erosion | `sediment_physics.py`: parameter construction, median, dry-rain demand and wet-law step |
| Characteristic transport | `characteristic_transport.py`; `characteristic_sparse.py`; Numba/CSR CUDA counterparts; `sediment_event.py` phase reconciliation and integration |
| Pond and splash | `experimental_hydrology.py`; `pond_network.py`; `pond_hydraulics.py`; `pond_transport.py`; `splash.py`; `pond_bed.py`; `pond_event.py` |
| Completion and restart | `complete_event.py`; `checkpoint.py`; `pond_checkpoint.py`; exact deep-store source guards in `sediment_bed.py` |
| Native bed | MAPLE `surface/active_layer/exchange.py`, `surface/voxels/transfer.py`, `surface/availability/exchange.py`, `water/step.py`, windowed transaction counterparts and staged topographic commit |
| Rounding and reservoir checks | `conservation.py`; MAPLE `surface/voxels/_numerics.py` |
| Reference replay | `legacy_experiment.py`, `legacy_transport.py`; extended `legacy_driver.py`, `legacy_native.py` and GPU counterparts |

For scientific equivalence test rainfall integration; analytic soil-column balance; one-cell water roots; converging D4 networks; zero/supply-limited class pickup; single-packet travel and exponential survival; merged-bin transmission; mass arriving at dry/blocked/outlet cells; active-layer refill and burial; retained pond storage and overflow; splash tails at closed/open boundaries; net cancellation versus real threshold crossing; and event-end water/sediment accounting. Then test same-backend wet pause/save/load/continuation against an uninterrupted run, followed by CPU/GPU comparisons within unchanged declared bounds. A passing conservation test alone does not prove timing, sorting or erosion magnitude.

For closer numerical agreement, these compact algorithm details supplement the physical equations:

1. Sum donors sequentially in S/W/N/E slots, with exact zero for missing donors. Form base=h_c+c(Q_in,old−q_old), then R=base+cQ_in,new, rather than freely reassociating equation (6).
2. Bisection starts lo=0 and width=R. Repeat the configured number of times: width←width/2; mid←lo+width; evaluate trial=((((√mid·mid)·k)·c)+mid); if trial<R, set lo←mid. The comparison is strict. For exactly zero k and finite positive R, set lo=R analytically. Then q_new=(√lo·lo)·k, h_new=R−q_new·c, u=√lo·k. This spells out the source's grouping and lower-endpoint policy.
3. Newton defaults to 50 iterations. With a=c k, its initial point is R/[1+a√(R/(1+a√R))]. It updates the bracket using the same trial expression, safeguards a nonconverged step that leaves the bracket with a midpoint, and stops when the residual is exactly zero or the proposed step is at most 16ε times the new point. It then seeks a strict lower point using offsets 0,1,2,4,…,64ε; if this does not succeed, it bisects the retained bracket toward a 4ε relative width, with a 1200-halving guard. The source handles zero/underflowed conveyance explicitly. This is numerical root selection, not another erosion law.
4. The default exponential pickup KE is evaluated as exp(−180 r_mm/s), after forming rain_mm/s=1000r, rather than re-expressing the exponent through I_mm/h. Sediment-velocity decay uses the scalar exponential grouping given in section 6. Retain the stable expm1/log1p and log-sum-exp forms for infiltration, deposition and merging, and do not enable unsafe fast-math reassociation when seeking matching results.

### 12.5 Legacy replay as a separate reconstruction target

The default benchmark replay holds the initial composition and bed fixed and does not request actual MAPLE removal. It evaluates wet laws with the selected depth time level, previous depth by default, and new water velocity. The extended driver also offers current and post-infiltration depth explicitly. Physical step and reports use whole seconds, with Δt=1 s for accepted replay. A source assigns its own exponential distance to a downstream walk: it credits (1−exp(−Δx/L)) of its detachment rate locally and exp(−nΔx/L)−exp(−(n+1)Δx/L) to the nth downstream cell. The source's L remains in force along that walk; downstream deposition is not delayed by arrival time.

Legacy walking stops on the first ring/inactive/terminal condition, at its vanishing-fraction test 10⁻¹⁹Δt, or after the configured distance-derived count max[int(limit/Δx+0.5),2]. Distance limits are 10 m for diffuse, 100 m for concentrated and 500 m for suspended transport. Ring/inactive deposition is recorded as diagnostic credit rather than debited from an active bed. Terminal-pit and aspect-zero behavior differs between the extended native driver and the narrower accepted Plot1 replay; use the identified driver source when reproducing those cases.

For cell/class mobile mass M, sediment flux Q=Mv_s/Δx, source detachment rate d and source-walk deposition rate p, the donor-first pool update is

$$
M_raw,new = [M_old/Δt + (Q_in,new − Q_old + Q_in,old)/2 + d − p]
            / [1/Δt + v_s/(2Δx)].                                  (14)
$$

Negative M_raw,new is set to zero and an explicit effective clipping source C=−M_raw,new[1+Δt v_s/(2Δx)] is recorded. Trapezoidal export Δt(Q_old+Q_new)/2 and endpoint export ΔtQ_new are both diagnostics; they are not identical quantities. The extended CPU driver's optional order-dependent deposition erasure is off by default, requires legacy source order and is refused by the CUDA replay. This algorithm is valuable for matching the legacy program but is not the finite-inventory conservative transport of sections 5–7. Its source-assigned instantaneous walk, unlimited supply and clipping term must all be retained if replay, rather than the conservative model, is the target.

## 13. Layered soil water, evaporation and plant withdrawals (subsurface release)

*This part is additive. Sections 1 to 12 describe the surface-erosion formulation of the historical reference release, including its dry-again assumption at the end of an event; they are unchanged. This part describes the opt-in layered subsurface water formulation of the subsurface release. In that formulation soil water and the wetting history persist across events and no dry reset occurs. Statements about code refer to the declared behaviour of the kernels, not to field performance.*

### 13.1 Scope

This part describes the opt-in layered soil-water formulation of MAPLE-SYRUP for the combined MAPLE–SYRUP–LEAF program. SYRUP owns every physical water
quantity: standing surface water, soil water in a configurable stack of layers, infiltration, drainage, redistribution, soil and surface evaporation, and the
accepted withdrawals that plants request. MAPLE owns the sediment bed and its active layer and supplies the soil texture. LEAF owns plants, roots and demand.
The temporal coordinator (provisionally named MASY) only decides which interval is wind, rain or interevent. Wind, rain (with its recession) and interevent
intervals never overlap. Evaporation, transpiration and growth act only in interevent intervals; they are never applied retroactively to the duration of a wind
or rain event, although the calendar advances throughout. In the current dated Phase 1 calendar the clock advances through wind, rain and recession exactly as it
does through interevent time; interevent processes are simply inactive in the former. (The separately versioned native daily-recharge source of Section 13.11 distinguishes a nominal ordinal from physical time; that convention does not exist in this dated calendar
and nothing here should be read as describing it.)
No process silently resets soil water or the wetting history at an event boundary.

The formulation is for a fixed bed, fixed layer geometry, fixed hydraulic properties and fixed prescribed cover. It is not coupled to evolving sediment
transport: conservative remapping of the soil profile after erosion and deposition and a texture-to-property method are later work, as is the use of LEAF
vegetation for rainfall splash. It is a numerical formulation; it has not been validated against field soil-moisture data (a comparison with observed shallow
profiles is planned), no time step or site parameter set is recommended, and automatic recovery of the wetting history between storms is not provided.
Which parts have been implemented on CPU and CUDA, and what is qualified for restart, is stated in Section 13.10 with its limits; the formulation itself does not depend on it.

### 13.2 Heritage and what is original here

The model is Tietjen-inspired, not a transcription. Tietjen, Zehe and Jeltsch (2009) describe two soil layers with
Green–Ampt-type matrix infiltration beneath a vegetation-dependent onset of ponding, shrub-enhanced bypass flow to the
lower layer, drainage above field capacity and a moisture-gradient exchange between layers; Tietjen et al. (2010)
applies the same hydrology in a climate-change study. The SYRUP code was written against three later descendants of
that hydrology that we downloaded: the GitHub biocrust extension of Baldauf, Cantón and Tietjen (2023) and the two Dryad
EcoHyD packages of Irob et al. These are not verified copies of the original 2009 program, and we call them
*descendants*. Wherever this part says "the reference" it means the descendant source file named in the appendix, and
wherever it says "the paper" it means Tietjen et al. (2009). Its published prose has been read directly for three points: fillable
porosity is field capacity minus the cell's own current moisture (section 2.1, paragraph 15); the layer exchange uses a donor-depth
conductivity times a calibration coefficient as a heuristic with stated qualifications (section 2.2, paragraph 18); and the aspect
factor and the cosine of inclination, with the table attributed to Shevenell (section 2.3, paragraph 20 and Table 1). The equation
images themselves have not been visually verified (the publisher images could not be retrieved), so the specific equation numbers
and forms quoted below rest on an author-linked transcription of the paper, not on the publisher's equation images. Where the downloaded descendants differ from the paper's described form, the difference is reported as a version difference; this part does not assert that any difference is an error. Three kinds of departure are distinguished throughout: version differences between paper and
descendants, SYRUP numerical extensions (for example continuous-time forms of hourly rules) and decisions taken by the user for
the combined model.

### 13.3 State, geometry and units

Every cell carries water-equivalent depths w_l (m) in L layers whose edges are supplied by the user, strictly increasing
from zero. Volumetric moisture is θ_l = w_l/h_l. Each layer has residual θ_r, field-capacity θ_fc and saturation θ_s, with
0 ≤ θ_r ≤ θ_fc ≤ θ_s ≤ 1 and θ_r < θ_s; the matching depths are the products with h_l. Volumes are depth times cell area.
Cells are a flat index with an explicit active mask; inactive cells are bitwise unchanged by every stage. Physical water and flux arrays use
64-bit floating point; masks and indices are Boolean or integer arrays.

The surface-water depth H (m) is the native MAPLE water depth array. In each accepted payload the lifecycle state references that array rather than
copying it, so there is one surface-water authority; this is a property of each accepted state, not a claim that earlier states are mutated in place. Two further per-cell quantities describe matrix infiltration: the
*wetting history* J (m), a hydraulic coordinate that is not a water store, and the *lifetime intake* (m), the cumulative
water actually admitted. They are kept separate on purpose: a future recovery rule may change J, but physical water,
and therefore the intake ledger, can only change by a real transfer.

Soil texture is obtained by reducing the actual MAPLE bed to the user's layers. Starting at the material surface the
column is the active layer (counted once, in the top soil layer) followed by the occupied voxels from the top down; each
segment's height is its actual mass divided by ρ_b·Δx·Δy, never the nominal voxel size, so empty voxel space is not soil and
a partly filled top voxel has its actual height. A soil layer receives the overlap-weighted fraction of each segment's class
masses; the class fractions follow. Nothing is relabelled as clay, silt or sand. **No hydraulic property is inferred from
this texture in Phase 1**: conductivity, suction, retention thresholds and the diffusion coefficient are explicit inputs.
A cell whose material does not reach the bottom layer edge, or whose top layer is thinner than the active layer, is refused;
nothing is invented below the bed.

**Effective-property assumptions.** The hydraulic properties of a layer — residual, field-capacity and saturation moisture, the evaporation stress threshold,
the interface conductivity and the diffusion coefficient — are common to all cells and are supplied by the user. The matrix conductivity, suction and vegetation
factor, the preferential-flow background coefficient, the species contributions, the cover, the friction factor, the initial wetting history and the active mask may
be given as scalars or as per-cell maps. The texture reduction above is computed and retained so that a later method can use it, but it does not choose any of these
values in this formulation; a user who wants properties that follow grain size must choose them explicitly. Values in the example parameter files are numerical test
settings and are not field defaults.

### 13.4 Vertical processes

#### 13.4.1 Matrix infiltration with a persistent wetting front

The top layer receives water from the cell's offered surface pool. Let K be the conductivity (m/s), ψ the suction (m), g the
vegetation factor in [0, 1] and r the incoming rain rate. At the start of an attempt the local top-layer deficit is

  b = ψ · max(θ_fc,1 − θ_1, 0)  (m),

held fixed during the attempt. This follows the paper's definition of fillable porosity (field capacity minus the cell's own
current moisture); the descendants instead use saturation minus the domain-mean top-layer moisture, a version difference
that we have not classified as an error.

A cell with standing water at the start of the interval is ponded. Otherwise, if r ≤ K every offered drop is admitted up to
the layer's room. If r > K, ponding sets in once the history reaches the threshold

  F_s = g b K / (r − K).

From a fresh history this is the paper's ponding time t_s = g b /[(r/K − 1) r] multiplied by r. With an existing history the
remaining time is max(F_s − J, 0)/r, so the history is never restarted at a call boundary. Before onset the admitted
amount adds to J unscaled; after onset the hydraulic increment x over duration τ solves the exact implicit equation

  x − b ln(1 + x/(J + b)) = K τ,

the physical candidate is g·x, the admitted amount is the smaller of g·x, the pool still available and the room left, and J
advances by the admitted amount divided by g (in this ponded branch only, g = 0 admits nothing and leaves J unchanged; the low-rate branch r ≤ K and the unscaled pre-ponding part still admit up to the available room even when g = 0, by the original placements). Newton iteration with a
relative tolerance derived from MAPLE's floating-point bound solves the equation; a cell that fails to converge in 64
iterations refuses the step and is never clipped. The pool is supplied once by the owner of the time step: matrix
infiltration never adds r·dt itself, and r serves only as the onset descriptor.

Two consequences are deliberate. First, the vegetation placements are those of the paper: g multiplies the entire ponded
contribution while the pre-ponding part is unscaled (user decision, 2026-11-10). The intake capacity therefore drops from r to
r − (1 − g)K at onset; the step reports the count of onsets and does not smooth the jump. Second, the reference's hourly
Peschke approximation is replaced by the exact integration above, so the production law is a persistent cumulative
Green–Ampt history and not the descendant's hourly formula. The hourly formula remains available only as a comparison
helper. This is a numerical and physical extension and does not reproduce EcoHyD results identically.

#### 13.4.2 Preferential (bypass) infiltration

The reference sends a fraction of the standing water to the lower layer once per hour: FL2 = min(H·f·maxFL2, maxAmountFL2),
where f = (a₃ + C)/(1 + C), C is the cover-weighted lower-layer root sum and a₃ = 0.1, 0.5 or 0.8 according to whether the
geometric-mean conductivity K_geom = √(K_s K_u), with K_u = K_s/(1 + 30/26)³, lies below 1 mm/h, below 10 mm/h or above.

SYRUP generalises this to L layers with *receiver weights*. A background soil vector b (explicit; absent or all zero disables
the background pathway) and one vector u_s per LEAF species give the layer map

  g_l = a₃ b_l + (1 − a₃)/(1 + C) Σ_s c_s u_sl,

where c_s ≥ 0 is the species' per-cell contribution and C sums only species whose weights are not all zero. Weights are
finite and nonnegative and need not sum to one; a positive vector is normalised for allocation, so [0, 1, 1] sends equal shares
to layers 2 and 3, and an all-zero vector disables that species. These weights are species traits owned by LEAF and are not
root-uptake fractions. When the background is enabled Σ_l g_l = (a₃ + C)/(1 + C), which reproduces the two-layer reference
when every vector is [0, 1]; the module uses this closed form so the hourly fraction β = maxFL2 · Σ_l g_l never exceeds one in
floating point.

The hourly fraction becomes a continuous rate k = −ln(1 − β)/3600 s⁻¹ (infinite for β = 1, zero for β = 0), so that one
isolated hour removes exactly the fraction β of the standing water. Over a step dt the attempted amount is
H(1 − e^(−k dt)), limited by *one* aggregate cap, the maximum intake rate times dt, shared by the background and all species.
The attempt is divided as r_l = g_l/Σg among the receivers from the top layer down; each receiver is limited by its remaining
saturation room and by the water still standing. A share a receiver cannot take stays on the surface and is not offered to
another layer. Background and vegetation therefore never spend the supply or the cap twice.

#### 13.4.3 Drainage and redistribution

After intake, a gravity cascade acts from the top: water above field capacity moves to the next layer, and with an *open* bottom
the lowest layer's excess leaves the profile as drainage. With a *closed* bottom each layer forwards no more than the remaining
pore space of all deeper layers, evaluated on the post-addition storage; the remainder stays above field capacity within
saturation, nothing leaves, and nothing is pushed upward. Any water that would exceed a layer's saturation when it is added
returns to the surface and is reported, never discarded.

Redistribution between neighbouring layers is a diffusion-type exchange taken pair by pair from the top. For layers i and
i + 1 define s = 1/h_i + 1/h_{i+1}, a conductance rate G s with G = D/(centre separation), and the exact two-compartment amount

  Δ = (θ_i − θ_{i+1}) / s × (1 − e^(−G s dt)).

The direction is taken from the pair gradient as it stands after the earlier pairs of the same step. The transfer is limited
before it is applied by the donor's water above residual and by the receiver's remaining room, and both layers change by the same
number. In the Tietjen mode D depends on the donor layer: D = d·K_ij·h_donor, with the dimensionless calibration coefficient d
and the explicit interface conductivity K_ij; this is the donor-depth heuristic of Tietjen et al. (2009), section 2.2 (its printed equation number, 9, is not visually verified), and `WaterCell::layerDiffusion` in the
descendants, which applies it once per hourly pass with K in mm/h, so the conversion to a per-second rate is direct.
The historic mode with one D per interface is retained for earlier columns. Exchange coefficients, K_ij and d are inputs; neither
the literature table nor the first observational fit constrains them as universal physical parameters.

#### 13.4.4 Evaporation

Evaporation draws on the shared terrain-applied PET (Section 13.5). Surface water loses PET·(1 − C/2)·dt at most, limited by the
standing depth. The soil branch has two fields: a combined potential rate PET·(V₁ − V₂C)·E_P (V₁, V₂ the canopy coefficients,
E_P the site factor, all dimensionless) and an evaporation share

  s = 1 − clip(a C − b₀, 0, 1),

where a and b₀ are the transpiration-fraction regression coefficients. The column then limits the combined loss by the water that
can actually be withdrawn and applies the share afterwards:

  demand = (combined potential rate)·dt·m(θ₁),  limited = min(demand, max(w₁ − w_r,1, 0)),  actual E = s · limited.

The stress multiplier m is 0 at or below residual, (θ₁/θ_stress)² between residual and the stress threshold and 1 above it. Only the
actual E is debited. The remaining (1 − s) part of the limited combined loss stays in the layer for LEAF's separate transpiration
request. This ordering (cap, then share) is the user's decision of 2026-11-10, and it preserves the reference's order, which caps the
combined upper-layer loss before labelling it evaporation or transpiration. A literal copy of the combined loss as evaporation
plus a later transpiration debit would take the same water twice, and is refused by construction. The clip of the transpiration
fraction at one is a bounded adaptation of the source, where the raw fraction can exceed one for some published coefficients;
the evaporation diagnostic matches the source whenever a C − b₀ ≤ 1. No E + T ≤ PET cap exists, so LEAF must keep its own
requests consistent with the PET it shares.

#### 13.4.5 Transpiration withdrawals

This section states the contract between LEAF and SYRUP. The SYRUP side (a zero-time, state-bound withdrawal on the layered lifecycle) is implemented. LEAF's side
(the biology calendar, the per-plant PET reduction of Section 13.5 and the withdrawal request) is available in the LEAF source named in Appendix 13-C, and the file-driven scheduled run of Section 13.10 joins an actual LEAF session to the layered water owner.
These are bounded components exercised on a small fixed-geometry fixture; Section 13.10 gives their exact status. For one interval LEAF
forms, for each plant, a requested water volume spread over cells and layers by that plant's root weights, converts it with the cell area,
adds the requests of all plants in each cell and layer, and sends SYRUP the aggregate request per cell and layer in metres of water. SYRUP's rule for
each cell and layer is
  available = max(w − w_r, 0),  accepted = min(requested, available),  unmet = requested − accepted.

The common fulfilment fraction accepted/requested is returned to LEAF, which applies it to every root in that cell and layer;
there is no priority among plants, no redistribution of unmet demand to wetter layers, and no root plasticity. LEAF computes
the water-supported growth fraction as the root-weight-weighted sum of these common fractions (not the minimum over any one location), and growth is LEAF's calculation. SYRUP
debits the accepted water exactly once. A withdrawal takes zero time, acts only in an interevent interval, and is bound to the
current accepted state so a stale or repeated request is refused. The common fraction is a proportionate allocation: every requester in the cell and layer receives the
same share of its request. Roots are allocated proportionally: a plant's request is spread over the cells and layers its roots occupy by fixed root weights, and nothing in the exchange changes those weights (no root plasticity, no preference for wetter layers). SYRUP never lets a withdrawal take more than the layer's water above residual, and it never takes the same water through the evaporation share (Section 13.4.4)
and a transpiration debit; LEAF's request is placed against the water that remains after the accepted evaporation.

*Worked example (water-supported growth).* A plant requests D = 100 units of water with root weights 0.5 and 0.5 on two layers of one cell. The layers hold 25 and 200
units of available water. The requests are 50 and 50; the accepted amounts are 25 and 50, leaving 0 and 150; the supported fraction is
S = 0.5·(25/50) + 0.5·(50/50) = 0.75, so 75 % of otherwise planned growth proceeds. The unmet 25 is not taken from the second layer. With several cells, the same
rule runs per cell and layer. Suppose plant A (D = 100) has weight 0.5 in cell 1 and 0.5 in cell 2 in its top layer, plant B requests 50 in cell 1's top layer, and
cell 1 has 25 units available while cell 2 has 200. In cell 1 the total request is 100, so the common fraction is 0.25 and A receives 12.5; in cell 2 the fraction is 1 and
A receives 50. A's supported fraction is 0.5·0.25 + 0.5·1 = 0.625 (62.5 of 100 units), and B's is 0.25. Water amounts close independently of these growth fractions.

### 13.5 Potential evapotranspiration and terrain

Potential evapotranspiration is a daily reference demand supplied to both SYRUP and LEAF, with one calendar, one set of units
and one derivation of humidity. The first computed method follows the descendants' Hargreaves form,

  PET = 0.0023 (T_mean + 17.8) √(T_max − T_min) Ra  (mm day⁻¹),

with Ra already expressed as an evaporation equivalent in mm day⁻¹:

  Ra = 15.392 d_r (ω_s sin φ sin δ + cos φ cos δ sin ω_s),
  d_r = 1 + 0.033 cos(2πJ/365),  δ = 0.4093 sin(2πJ/365 − 1.405),  ω_s = arccos(−tan φ tan δ).

The source comments attribute the temperature form to Hargreaves (1974) and the radiation routine to Maidment's *Handbook of
Hydrology* (p. 4.31); these are the descendants' attributions only, and no bibliographic entry for them is given here. The
temperature form is the same as that of Hargreaves and Samani (1985). The constants are *not* interchangeable with the FAO-56 values
(Allen et al., 1998) for reproduction: the radiation coefficient 15.392 differs from the FAO-56 equivalent 15.335 by about 0.37 % taken
alone, and the declination phase 1.405 differs from 1.39, whose effect on Ra varies with date, latitude and polar regime. No single
percentage difference in Ra is claimed. J is the Gregorian day of year of the explicit date, with leap days, and the denominator stays 365, so 31 December of a
leap year is J = 366; the descendants index a fixed 365-day year and have no leap days. Polar day and night are handled analytically,
and cold-day negative values (T_mean < −17.8 °C) are clamped to zero and reported. Penman–Monteith is a declared hook that refuses
until its inputs are defined. A user may instead supply an explicit daily PET together with the daily mean temperature, which plant processes always need. Two levels must be kept apart. The low-level PET calculation can accept such a raw PET value with no latitude and no daily extrema. The integrated MAPLE–SYRUP case and layered setup, however, always require the MAPLE case's `location.latitude_deg`: the setup binds the latitude and its hemisphere, which also fixes the terrain table below, whatever the PET method. A user must therefore never omit the latitude field from the case, even when PET is supplied explicitly.

The terrain factor multiplies PET once, by aspect and by cos(slope): flat (slope < 5°), 1.00; N 0.90; NE 0.95; E 0.98; SE 1.03; S 1.10;
SW 1.05; W 1.02; NW 0.97, a table that the source and Tietjen et al. (2009), section 2.3 and Table 1, attribute to Shevenell; no separate Shevenell reference entry is given. For a negative latitude the user chose to
reflect north and south (N↔S, NE↔SE, NW↔SW) and leave E, W and flat unchanged. The equator uses the northern table by declaration.
Aspect labels are downslope compass directions with geographic north assumed; the caller maps grid orientation. The latitude comes
from MAPLE's `case.yaml` `location.latitude_deg`, with no default. Because the terrain-applied PET already contains aspect and
slope, downstream evaporation must not apply them again. Integration over an interevent interval uses the scheduler's exact
(date, seconds) chunks at the uniform daily rate, and refuses to run for wind, rain or recession phases; there is no catch-up.

**Per-plant (canopy-weighted) PET.** SYRUP owns the terrain PET field (mm day⁻¹ per cell). LEAF reduces it to one demand per plant by an area-weighted mean over
the plant's canopy: PET_p = Σ_c A_pc·PET_c / Σ_c A_pc, where A_pc is the exact geometric overlap of plant p's canopy circle with cell c (chord-length integration;
cells wholly inside contribute their full area; no sampling and no uniform touched-cell weights). The result is one number per plant that LEAF's existing demand law then
uses; root weights and the allocation in Section 13.4.5 act afterwards and are unchanged. Canopy area outside the domain is dropped from numerator and denominator; a plant whose canopy
covers no valid cell makes the build refuse, and there is no site-mean fallback. The weights are held as a sparse per-plant list, never as a plants-by-cells array. The weights depend only on canopy geometry and the valid-cell mask; they do not depend on roots, root layers or soil water, which are used only afterwards by the allocation of Section 13.4.5. This reduction
is a LEAF function. It does not alter the PET the water kernels use, so soil evaporation (which uses the cell's own PET and cover) and a plant's demand are different uses of the same field.
In the qualified interfaces the evaluation is available on CPU and CUDA; it is a bounded component, not a coupled run.

### 13.6 Operator order and time stepping

A *storm step* over [t, t + dt] does the following, each stage being the already-qualified function:
(i) add rain once to the standing water; (ii) preferential infiltration from the pool; (iii) matrix infiltration of the remainder,
with the original standing depth as the contact indicator and the actual rain rate as the onset descriptor; (iv) one column update
with no added water and no evaporation (gravity, saturation return, redistribution); (v) the local-inertial surface router from the
accepted start time, with the column's surface return added to the pool; (vi) one closure packet comparing every cell's and the
whole domain's water balance against MAPLE's floating-point bound. An *interevent step* is the same chain with zero rain: retained
pond water continues to enter by the preferential and matrix stages, the surface branch evaporates actual pond water, one column
update applies gravity, the post-cap soil evaporation and redistribution, and the router runs afterwards.

This is a first-order operator split. The reference runs infiltration, runoff and diffusion hourly and evapotranspiration once a day
after diffusion; here evaporation precedes redistribution inside one call. The size of the splitting error depends on the step and is
reported only for the numerical study in Section 13.8.

Time stepping is explicit and bounded. A storm has a maximum and minimum step (defaults 1 s and 1/1024 s), a retry limit per step
(12), a step budget and a recession limit (86 400 s). Only a late hydraulic rejection shortens the step: dt is halved and every stage
reruns from the original accepted water, so trial intake, history advance and drainage of the failed attempt are discarded. After an
undisturbed step at the cap the cap doubles up to the maximum; after retries the cap becomes the reduced step. Interevent forcing
requires an explicit maximum and minimum and has no default daily step. An interval is complete only at its declared end, never
because the surface became quiet. A storm is complete only when, for a 60 s hold, the largest depth change is ≤ 10⁻⁸ m, the largest
unit discharge ≤ 10⁻¹⁰ m² s⁻¹, outlet discharge ≤ 10⁻⁹ m³ s⁻¹, depression excess depth ≤ 10⁻⁸ m and excess volume ≤ 10⁻⁶ m³ (the pond flow-end
gates), after rain has ended. Rain ending and completion are different events.

Every function returns a new state or raises; the caller adopts the whole candidate or drops it. A refused step publishes nothing.
Closure uses only MAPLE's floating-point bound, 4·n·ε·(largest operand), with term counts derived from each stage's own operation
count. The lifecycle layer above the storm and interevent owners carries soil water, retained surface water, face discharges, J
and lifetime intake exactly across every boundary: storm → interevent (E, then zero-time withdrawals) → boundary → next storm.
Time, ledgers and a native-clock generation advance in a way that is checked at every entry.

**Process gates.** Which processes act in each kind of period:

| Period | Rain, infiltration, routing, closure | Soil/surface evaporation | Transpiration withdrawals | LEAF growth | Calendar |
|---|---|---|---|---|---|
| Interevent | none (retained pond water still enters) | active if enabled by the event file | active if enabled | active if enabled, on the growth grid | advances |
| Rain event, including its recession until quiet | active | inactive | inactive | inactive | advances |
| Wind (not available in the dated scheduled run) | n/a | inactive | inactive | inactive | would advance |

Inactive means not applied at all: nothing is caught up afterwards over the duration of a rain or wind period. Growth credit earned in interevent periods is flushed at the last growth-enabled endpoint before a rain or wind event, and a year end that falls inside an event is applied by the next open interevent step. The growth grid is a fixed cadence of 1 to 7 days (set in the run configuration), and records are split at local midnights and grid points.

### 13.7 The wetting history across storms

By default J is retained from one storm to the next. This is a choice, not a recovery model: neither the paper nor the descendants fix
a physical drying rule, and automatic recovery is deferred while general repeated-storm infiltration remains unqualified. The one
supported exception is an explicit, controlled test reset. It is available only at a closed boundary between episodes, requires the
active surface to be *exactly* dry (bitwise zero) and the faces, outlet discharge and depression excess to lie within a declared quiet
policy, and then sets J to zero on active cells. Soil water, lifetime intake, time, ledgers and counts are preserved bit for bit; a
source-bound receipt records the hashes before and after. A pond, even a tiny one, is carried and refuses the reset. Nothing infers a
reset from rain ending, a file name, wind, a checkpoint or a schedule boundary.

### 13.8 Numerical behaviour and its limits

Backends. The NumPy implementation is the definition of the operation order. The Numba kernels are compiled without fast-math and loop over cells and layers in that order, and the CUDA kernels use one thread per cell with the same expression order. The kernels are written to agree, but agreement is established by tests of each component, not by argument: in the bounded timestep study, twelve same-step NumPy–Numba pairs agreed bitwise, and the CUDA kernel tests declare a relative tolerance of 2×10⁻¹² and an absolute tolerance of 10⁻¹⁴ against the NumPy reference, requiring bitwise equality only in the specific cases those tests list (for example zero diffusivity). Differences between implementations can arise from library mathematical functions (`expm1`, `log1p`, `log`), from the order of floating-point operations and reductions, and from device arithmetic; this part does not claim that these are the only causes, nor that any other configuration is bitwise identical. The tolerances are those declared in the kernel tests; the results of running them are recorded in the release's qualification record, not in this part.

GPU computation uses 64-bit floating point throughout. Conservation closure is checked against MAPLE's floating-point bound (4·n·ε times the largest operand) rather than an empirical epsilon, a failed closure refuses the step, and no tolerance is raised silently. Memory is handled by declared admission: for each stage the model's arrays that the water code and its caller hold are estimated from stated formulas and compared with a fresh availability reading before that stage allocates. This covers the declared model arrays only. Interpreter and library metadata, just-in-time compilation, allocator pools, device context and whole-process memory are excluded, some coefficients are analytical and have not been measured, and a reading of available memory is not a reservation. A single warm 32×48-cell probe of checkpoint saving measured a smaller peak than its plan, but one case is not a proof of an upper bound for other sizes. No run-time or speed-up claim is made.

Evidence status of the numerics. Everything above rests on small fixtures: tiny flat beds, 2–3 layers and a native 9f dense test bed of a few tens of cells. These
establish bounded closure, agreement between backends within the stated tolerances and exact continuation across a checkpoint on those cases. They do not establish performance, scaling to large
domains or whole-process memory on CPU or CUDA, and no field validation has been done. Calendar runs, file initialization and checkpoints are components that
have been exercised individually; Section 13.10 states which, and a statement in this part does not imply any of them for a different source or domain.

Refinement study. A bounded study followed 24 trajectories (two and three layers, dry and wet, NumPy and Numba, three successive
refinements) on a tiny flat bed to a final time of 249 s. Twelve same-step backend pairs agreed bitwise on every physical field, rainfall
accounting was analytic in all cases, successive errors halved (first-order convergence), and the largest independent closure residual was
1.7×10⁻¹⁶ m³. It supports the claim that the numerics are bounded and convergent in that setting. It does **not** establish a recommended
time step, behaviour across the infiltration onset on sloping terrain, runoff, seasonal behaviour or field agreement.

Quantities that remain outside the claim: calibrated K, ψ, g, d and retention thresholds for any site; the proportion of bypass flow in
any soil; transpiration partition beyond the declared user law; and the temporal derivation of a daily PET from sub-daily weather. The Tabernas
parameter file in the downloaded source (K_s 6.9 mm/h, ψ 166 mm, d 0.05) and the earlier diffusivity fit are illustrations only.

### 13.9 Planned extensions (not part of the present formulation)

**Phase 2** (evolving soil geometry, conservative remapping after erosion and deposition and a texture-to-property method), **Phase 2.5** (an adapter from LEAF vegetation to the splash physics and LEAF-driven cover feedback)
and **Phase 3** (observational validation design) are unchanged, queued and not started here. Until Phase 2, the hydraulic properties and the layer geometry are the fixed, explicit inputs described in Sections 3 and 4. Phase 1.5 (daily small-rain recharge) is now a native capability of a separate source package and is described in Section 13.11; it is not part of the C1 release formulation above.

Update (2026-11-14): the statement above is the status of the C1/N15 releases and is kept as history. Phase 2.5 is now accepted at a bounded scope and is described in Section 15. Update (2026-11-30): **HISTORICAL/SUPERSEDED as a status.** Phases 2 and 2.5 are implemented and published, and Phase 3 has progressed beyond its plan into the studies of Section 16; none of the Section 13 limits above is thereby lifted for the C1 or N15 sources.

### 13.10 Component status and evidence

*Status as of the preparation date on the cover. Identities are in Appendix 13-C. "Bounded" means exercised on small fixtures (a 4×6 dense native test bed, two or three layers), fixed geometry and fixed soil properties. No statement below is a field, wind, moving-soil, large-domain, repeated-storm-recovery, vegetation-cover-feedback or performance result.*

| Component | Status |
|---|---|
| Layered water kernels, storm, interevent and lifecycle (NumPy, Numba) | Accepted for the stated sources. A portable scientific test lane of 154 selected low-level controls passed on the committed SYRUP against the exact native 9f MAPLE (150 on CPU with 4 GPU-opt-in tests unselected in the first run; all 154 including 4 CUDA controls in the later run). |
| File-driven initialization on the native 9f dense bed, CPU and CUDA | Bounded component accepted, including same-source CPU/CUDA setup equivalence on the tested cases; the native 39 bed is refused by a negative test. |
| Physical checkpoint save/load, CPU and CUDA codecs, including a completed storm | Bounded component accepted. A completed storm resumes as a completed storm and is never replayed. |
| Scheduled water-only command (v1), CPU and CUDA, with calendar-and-physical restart | Bounded component accepted at whole-occurrence boundaries. |
| LEAF biology and per-plant PET interfaces | Independently qualified as interfaces (CPU and a CUDA run). |
| Scheduled LEAF-and-water command (v2), NumPy, Numba and CUDA, pause and resume, shared active mask, SURFACE anchors | Bounded qualification on the committed sources with the real committed runtime (see the next row for the evidence). |
| Committed production runtime (v2, `production_committed`) on the committed SYRUP, LEAF, MASY and native 9f sources | Bounded qualification accepted: the real runtime preparation and verification and the model worker ran with the existing CPU and CUDA environments. The full public two-layer 4×6 dense example completed all three occurrences (1 day of interevent evaporation, transpiration and growth; a 0.25 s rain at 3600 mm/h with its native recession to genuine completion; 1 day of interevent) on NumPy, Numba and CUDA. Same-device pause after the first interevent, resume and pause after the completed storm, and resume to the end reproduced the uninterrupted run exactly on the CPU and on CUDA (the 44 state arrays identical; four biology files byte-identical). NumPy, Numba and CUDA agree on the physical state arrays with maximum relative difference 0 and on the biological arrays exactly. Of the 45 stored entries of a physical checkpoint, 29 are floating-point state arrays, 15 are other state arrays and one is a provenance record; the 44 state arrays are identical and the provenance record correctly differs by backend and source paths and is checked separately (13-C.5). The single plant (an initial 100 kg dry aboveground biomass) ended at 100.12256745482205 kg; its requested and accepted transpiration were equal (8.461372331859172e-5 m³, nothing unmet). Six refusal controls (unknown key, zero memory cap, wrong recipe pin, unreviewed receipt, wrong interpreter, wrong restart seal) refused before any step and left the accepted checkpoint unchanged. The run flags are `production_qualified: false` and `production_runtime_verified: true`; the first is not relabelled. The v1 water-only configuration still refuses `production_committed`. |
| Wind in the dated scheduled run, evolving soil geometry, texture-to-property method | Not provided. |
| Daily small-rain recharge (Phase 1.5) | Not in the C1 release. A separate native source (N15, Section 13.11 and Appendix 13-D) provides it as a Python API; bounded status and limits are in Section 13.11. |
| Field validation, large-domain, repeated-storm recovery, LEAF-driven cover feedback, performance or scaling results | Not provided. |

The recorded recipe and receipt identities of the release run, and why they are not reusable elsewhere, are in Appendix 13-C and the practical guide (Section 14.10).

### 13.11 Daily small-rain recharge and native storm fallback (Phase 1.5, source N15)

*This section describes a separate native capability (Appendix 13-D). It is a user-chosen simplification, not an exact reproduction of Tietjen et al. (2009, 2010), EcoHyD or MAHLERAN, and it does not alter the formulation of Sections 13.3 to 13.8.*

**Selection by amount.** Let P (mm) be the day's rain, I (mm/h) its intensity and T (mm) the caller's amount threshold (no default). P = 0 is a no-operation for rain; 0 < P ≤ T (equality included by the user's choice) attempts a simplified recharge; P > T runs the full native storm. A full storm lasts D = 3600 P/I s. Positive P requires finite I > 0, and D and the depth P/1000 must be finite and positive; everything is validated before any state changes.

**The recharge pulse.** The pulse is the uniform depth P/1000 m on every active cell, added to the top soil layer *as an external source*, and it passes through the same daily column body as a day with no rain, once. Following the Tietjen-type bucket convention that *field capacity controls drainage and saturation limits storage*, a layer above field capacity θ_fc may pass water down by the existing gravity-drainage rule (once per day; the day is a single operator step), the water entering a lower layer is limited by that layer's remaining room up to θ_s, and a layer at field capacity still has room, so a field-capacity profile is not treated as full. With an open bottom the drained water leaves the column under the existing rule and is reported as drainage; with a closed bottom nothing leaves, and the cascade is *capacity limited*: water that cannot move on stays above field capacity in the layer that holds it, never above θ_s. The fit test is applied to the final staged result (it must not reject the top-layer addition before the downward redistribution has used lower layers' room), and an overflow of *any* active column is a capacity failure.

**Whole-occurrence fallback.** A capacity failure discards the trial. The accepted original state is untouched and the full native storm with the **full** P is run from it: never the partial recharge followed by a storm, never a spatial mixture of recharge columns and storm columns. The retained surface water and unresolved flow that the state carries are never erased to make the recharge eligible.

**One daily update.** After a recharge, a zero-rain day or a completed storm, **one** 86 400 s soil update runs: diffusion, soil and surface evaporation with the potential-demand cap of Section 13.5 (each applied once). Transpiration requests from LEAF are separate zero-time requests accepted against the available water exactly once. Evaporation, transpiration and growth do not run during wind, rain or recession, and are not applied retroactively to those durations.

**Forcing times.** The storm's rainfall is built with the existing SYRUP forcing objects with *local* times [0, D] and a recorded physical origin (the clock when the storm starts); the absolute edges are origin and origin + D, and the native event carries `event_origin_s`. Local times and the absolute clock are kept apart so that a later storm at a nonzero clock is neither shifted twice nor rounded.

**Accounting.** The recharge is credited as external rain in the window and lifetime ledgers; internal transfers are not sources or sinks; drainage and evaporation are debited once. The modeled matrix and preferential intake of the *storm* branch, which come from the Green–Ampt law and the retained pond, are reported separately from the recharge amount, and the wetting history J and the cumulative matrix intake are **not** altered by recharge (no implicit recovery, no reset). Closure is checked against MAPLE's floating-point bound as in Section 13.8.

**Two clocks.** The nominal ordinal (the count of daily occurrences) is separate from the native physical seconds. A recharge or zero-rain occurrence advances the physical clock by exactly 86 400 s; a storm occurrence advances it by D plus the recession to genuine completion plus one 86 400 s day. A nominal year can therefore contain more than 365 physical days. This is an explicit new contract (`maple_syrup.daily_clock/1`); the dated calendar of Section 13.6 and old checkpoints are not reinterpreted.

**Backends, restart and status.** NumPy, compiled Numba and CUDA share the one column body. Version 3 physical checkpoints (CPU and CUDA) carry the closed daily cursor and can be written inside a storm; earlier V1/V2 helpers refuse N15 states and no migration exists. The bounded evidence (small 4×6 dense fixtures, one to three layers) and the exact independent controls are listed in `phase15_qualification.md` of the qualification directory; the runnable examples in `examples/native_daily_recharge/` reproduce the branches on the CPU. Known limits: the retained-wet one-day router CFL refusal, general repeated-storm recovery of J, and everything listed as not provided in Section 13.10; no field, wind, moving-soil, large-domain or performance claim.

**References.** The bucket layering and field-capacity/saturation convention follow the Tietjen water model (Tietjen et al. 2009; 2010) and its EcoHyD descendants cited in the layered-water references; the PET demand follows the Hargreaves–Samani form already described in Section 13.5. The small-rain method itself is the user's choice and has no external citation.

### Appendix 13-A. Implementation-relevant order, bounds and parameters

Use this with the equations above to reproduce the declared results. "Order" means the order of evaluation within one step; all values FP64.

**A.1 Column parameters (user supplied, common to all cells in Phase 1).** Layer edges (m, from 0); θ_r, θ_fc, θ_s per layer; layer-0 stress threshold
θ_stress (> θ_r,0); evaporation factor (must be exactly 1.0 when the staged E-only helper is used); `gravity_drainage` flag (false disables the whole
cascade, whatever the bottom option); `bottom_drainage` open or closed; diffusion mode "constant" (D per interface, m² s⁻¹, ≥ 0) or
"tietjen_donor_depth" (K_ij m s⁻¹ ≥ 0 and d ≥ 0). Every derived quantity must be finite and representable; one that overflows or vanishes is refused.

**A.2 Column step, in order (dt > 0; dt = 0 is the identity and refuses added water).** validate → add water and return the excess above saturation to the
surface → gravity cascade (open or closed bottom) → layer-0 evaporation (cap then optional share) → pair diffusion from the top, one pair at a time using
the current water → output checks (finite, ≥ 0, ≤ saturation + tolerance, per-cell closure). A cell with an invalid evaporation share is reported for that
reason. The per-interface exchange factors are computed once per step, not per cell.

**A.3 Matrix infiltration, in order.** deficit b from the accepted layer-1 water → room = max(θ_s depth − w₁, 0) → regime (contact, low rate, high rate with
history test) → unponded amount min(r·t_u, pool, room) → J += admitted → ponded duration τ → Newton solution of the implicit equation (≤ 64 iterations, relative step
tolerance from 8 terms of the MAPLE bound; a zero-τ or zero-b cell takes x = K τ) → candidate g·x → admitted amount min(g·x, pool_left, room_left) → J += admitted/g for
g > 0 → soil, pool, lifetime intake update. A cell with standing water at interval start is ponded for the whole interval, including recession with r = 0; with an empty pool it admits nothing and J is unchanged. A no-contact cell must satisfy pool ≤ r·dt within the bound.

**A.4 Preferential infiltration, in order.** attempted = min(H(1 − e^(−k dt)), q_max dt) → for each layer from the top: allocation = attempted·r_l, limited by room and
by remaining H → add to the layer, subtract from H. β = 0 → no intake; β = 1 → all of H (before the cap); dt = 0 → identity. Rejected shares are not reallocated.

**A.5 Evaporation staging.** Fields: terrain PET (m s⁻¹), cover C ∈ [0, 1], surface water H. Outputs: new H, actual and unmet surface E, combined soil potential rate, soil share.
Constructor refuses a canopy factor V₁ − V₂C that is negative at C = 0 or C = 1, a negative site factor and non-finite derived endpoints.

**A.6 Transpiration.** accepted = min(request, max(w − w_r, 0)) per cell and layer; scale = accepted/request, 0 for a zero request; inactive cells must carry zero request.
The operation is zero-time and advances a request sequence and revision counter.

**A.7 PET.** Raw explicit PET needs no latitude, but the integrated case always needs `location.latitude_deg`. J from the explicit date; polar clamps; non-negative clamp; mm day⁻¹ → m s⁻¹ factor 10⁻³/86400; terrain factor applied once and bound into the demand's identity.

**A.8 Conservation and tolerances.** Per-cell closure terms: preferential 4L + 4, matrix 2L + 16, column 4L + 7; global closures scale with N. Tolerance is MAPLE's
`volume_roundoff_bound_m3`, never a new empirical epsilon. GPU parity tolerance as in Section 13.8.

**A.9 Control defaults.** max_dt 1 s, min_dt 1/1024 s, retries 12, steps 100 000, recession 86 400 s; quiet hold 60 s with the five gates in Section 13.6. These are defaults of
the storm owner, not recommended values.

**A.10 Reference line map (tree-qualified).** GitHub snapshot: `WaterCell.cpp` 33–34 canopy factor; 48–75 surface evaporation; 84–92 soil potential and cap; 126–133 and 153–158
T and E; 251–281 aspect table; 355–369 a₃, bypass fraction and FL2; 378 fillable porosity; 384–390 vegetation function; 393–437 matrix infiltration; 449–462 drainage; 475–503 layer
diffusion; 549–552 K_u and K_geom. `WaterLandscape.cpp` 805–807 Hargreaves; 143–146 diffusion hourly; 153 ET gated at hour 23; 1281–1282 flat rule. `Weather.cpp` 141–144 radiation.
The two Dryad copies (identical to each other) differ in line numbers, have no crust branch and apply the site factor only to the upper layer (EPL1 at 71 and 74, TL1 at 107,
infiltration at 312–384, diffusion at 421–440, K_u and K_geom at 492–495).


### Appendix 13-B. Source trace (modules, functions and reference lines)

Module names refer to the SYRUP package `maple_syrup`. Line numbers of the reference source describe the downloaded descendant files; kernel line numbers are not given: the module and function names identify each element in the committed source. Reference-source lines are for the GitHub snapshot unless marked.

| Element | Module : function | Reference source |
|---|---|---|
| Layer stack, column step (addition, cascade, evaporation, pair relaxation, checks) | `subsurface` : `soil_layers`, `reference_step`, `step` | `WaterCell.cpp` 449–462, 475–503 |
| Matrix infiltration, persistent history | `matrix_infiltration` : `prepare_matrix`, `reference_step`, `_ga_increment_vec` | `WaterCell.cpp` 378–437 |
| Preferential infiltration, receiver weights | `preferential_infiltration` : `prepare_preferential`, `receiver_weights`, `reference_step` | `WaterCell.cpp` 355–369, 549–552 |
| Texture reduction | `soil_profile_texture` : `build_soil_profile_texture` | none (MAPLE native packing) |
| Surface and soil evaporation staging | `soil_evaporation` : `EvaporationPartition`, `stage_evaporation` | `WaterCell.cpp` 33–34, 48–75, 84–92, 126–133, 153–158 |
| Withdrawals | `subsurface_transpiration` : `withdraw_transpiration`; `interevent_transpiration` | none |
| PET and terrain | `weather_pet` : `potential_demand`, `hargreaves_pet_mm_day`, `terrain_factor`, `apply_terrain`, `integrate_interevent_pet_chunks` | `WaterLandscape.cpp` 805–807; `Weather.cpp` 141–144; `WaterCell.cpp` 251–281 |
| Storm and interevent steps, intervals | `layered_storm` : `layered_step`; `interevent_water`; `interevent_interval`; `layered_event` : `evolve_layered_event` | `WaterLandscape.cpp` 55–190 (order) |
| Lifecycle, controlled reset | `water_lifecycle` : `evolve_storm`, `evolve_interevent`, `request_withdrawal`, `reset_controlled_wetting_history` | none |

Appendix 13-C gives the source identities and storage schemas behind the component statuses of Section 13.10.

Qualified limits: closure uses the MAPLE floating-point bound only; GPU tests declare relative 2×10⁻¹² and absolute 10⁻¹⁴ tolerances; the timestep study covers 24 tiny flat-bed trajectories. Statements beyond these are not claimed.

### Appendix 13-C. Reproducibility: source identities, profiles and storage contracts

*For readers who reproduce or audit a component. Identities are filled from the release metadata of this build. The recipe and receipt are bound to the per-machine runtime stores of the release run; another machine's preparation yields different object ids and a different recipe, so these values document the evidence and are not reusable.*

| Item | Identity |
|---|---|
| SYRUP subsurface release | commit `{{syrup_commit}}` on branch `{{syrup_branch}}`; the layered-water source (109 files) has package SHA-256 `{{syrup_water_package_sha256}}` |
| LEAF | commit `{{leaf_commit}}`; package (23 source files) SHA-256 `{{leaf_package_sha256}}` |
| Native MAPLE (historical, explicitly pinned, not the latest MAPLE) | commit `{{maple_native_commit}}`; package SHA-256 `{{maple_native_package_sha256}}` |
| Scheduler (MASY) | commit `{{masy_commit}}`; package SHA-256 `{{masy_package_sha256}}` |
| Production recipe (SHA-256 of the recipe file) and component review receipt (SHA-256 of the receipt file), CPU | recipe `{{production_cpu_recipe_sha256}}`; receipt `{{production_cpu_receipt_sha256}}` |
| Production recipe and receipt, CUDA | recipe `{{production_cuda_recipe_sha256}}`; receipt `{{production_cuda_receipt_sha256}}` |
| Release state | the release source commits are pushed and verified against the remotes: {{sources_published}} |

**13-C.1 Source profiles.** The run command accepts a closed set of named profiles: `native9f_layered_factory_afca_cpu_v1` and `native9f_layered_factory_afca_cuda_v1` (the same SYRUP digest, differing in backend capability), and the earlier `native9f_layered_factory_95ef_cpu_v1`, kept for its historical artifacts and never rebound to the newer source. A package digest identifies an exact file set; a different tree is a different source and is refused.

**13-C.2 Physical checkpoint.** The physical state (soil water, J, lifetime intake, retained surface water and face discharges, a completed-but-not-ended storm, time and ledgers) is saved by named codecs: CPU `cpu_native9f_dense_lifecycle_v2` (profile `native9f_dense_lifecycle_cpu_v2`) and CUDA `cuda_native9f_dense_lifecycle_v2` (members `lifecycle_checkpoint_cuda_v2.json`, `maple_state.npz`, `lifecycle_state.npz`). A water-only combined artifact (`masy.native_water_combined_checkpoint.v1`) adds the schedule cursor and a sealed manifest; the LEAF run's joint artifact (`masy.native_water_leaf_checkpoint.v1`) holds `physical/`, `biology/`, `temporal.json` and a sealed manifest. An artifact loads only under the exact sources that wrote it, a water-only artifact is refused by a LEAF resume and the reverse, and a CPU checkpoint does not resume on CUDA.

**13-C.3 LEAF package and layout.** In the LEAF source used here, per-species quantities A and T are host arrays while D and U follow the compute backend; a generic all-CuPy utility is not that layout. The release is the committed LEAF named above, which is an explicit qualified delta on the earlier LEAF base and not an unchanged earlier commit.

**13-C.4 Dated clock.** In the LEAF scheduled run, native event and interevent instants must be exactly representable in the microsecond LEAF clock: a 0.05 s interval is refused with `leaf_instant_not_exact`, while a dyadic 0.0625 s interval is accepted. Old clocks are never rounded or rebound. The nominal-calendar convention of Phase 1.5 is a separate, new, versioned contract of the N15 source (Section 13.11) and is not applied to this dated clock.

**13-C.5 Comparison of CPU and CUDA records.** Of the 45 stored entries of the physical checkpoint, 29 are floating-point state arrays, 15 are other state arrays and one is a provenance JSON record. The 44 state arrays and the plant arrays are exactly equal (maximum relative difference 0); the provenance record differs by backend and source paths and is checked separately, as follows. The comparison of the CPU and CUDA artifacts of the release run allows, in addition to the expected backend, runtime and cursor differences, one further difference in the recorded scenario hash. The two complete scenario, weather and event file sets are byte-identical. The recorded weather digest covers the imported weather library file, whose path differs because the CPU and CUDA runs used independently sealed stores at different roots; the file hash, all equations and parameters, and the normalized weather agree. The metadata comparison permits this one additional path-derived hash difference, with the witness stored. Numerical tolerances and the run's source, model and restart guards were unchanged.

### Appendix 13-D. Native Phase 1.5 (N15) source identity

*Separate from the C1 identities of 13-C; no C1 value is rebound. Filled from the `native_phase15` block of the release metadata.*

| Item | Identity |
|---|---|
| N15 SYRUP source package | SHA-256 `{{n15_syrup_package_sha256}}`, {{n15_package_file_count}} files; file-by-file manifest SHA-256 `{{n15_source_manifest_sha256}}` |
| Native MAPLE (historical 9f, explicitly pinned) | commit `{{n15_maple_native_commit}}`; CPU package SHA-256 `{{n15_maple_native_cpu_package_sha256}}` |
| Root acceptance record of the last implementation stage | `{{n15_root_s4_acceptance_status}}`, file SHA-256 `{{n15_root_s4_acceptance_sha256}}` |
| Whole-phase receipt | status **{{n15_whole_phase_receipt_status}}**, `ACCEPTED_BOUNDED_NATIVE_DAILY_RECHARGE`, file SHA-256 `{{n15_whole_phase_receipt_sha256}}` (`phase15_acceptance.json`; binds the source and example programs, not these manuals). The S4 receipt above is the earlier, narrower capability acceptance |
| Publication | published: {{n15_published}}; first phase commit: {{n15_source_commit}} (filled by a later documentation-only refresh, since a commit cannot contain its own hash) |

The codec identities are CPU `lifecycle_checkpoint_v3` (policy `_V3_9F`, schema `/3`, profile `native9f_dense_lifecycle_cpu_v3`) and CUDA `lifecycle_checkpoint_cuda_v3` (own helper pins; the V1/V2 pins are untouched and refuse N15). The shipped `phase15_source_manifest.json` (114 files) and `verify_phase15_source.py` let a clone verify the package without private paths. The 114-file package identity must be supplied explicitly (`expected_syrup_digest`) to the source profile, so that C1 recipes cannot silently run N15 code or the reverse.

## 14. Phase 2: the evolving soil profile (formulation and limits)

*This section records the formulation implemented by the Phase 2 native API. It is independently qualified at a bounded native-API scope (whole-phase receipt `phase2_qualification.json`; source published per `phase2_publication.json`) but has no field validation, and it does not alter Sections 13.3–13.8, which describe the published Phase 1 formulation.*

| Native Phase 2 source identity | Value |
|---|---|
| Source commit (independently accepted model code; this document's own publication may follow it) | {{p2_source_commit}} (published: {{p2_published}}) |
| Source branch | {{p2_source_branch}} |
| SYRUP source package | SHA-256 `{{p2_syrup_package_sha256}}`, {{p2_package_file_count}} files; file-by-file manifest SHA-256 `{{p2_source_manifest_sha256}}` |
| Native MAPLE (historical 9f, explicitly pinned) | commit `{{p2_maple_native_commit}}`; CPU package SHA-256 `{{p2_maple_native_package_sha256}}` |
| Whole-phase acceptance record | SHA-256 `{{p2_whole_phase_acceptance_sha256}}` |

The Native Phase 2 source is a **different identity** from the historical CLI release C1 (`{{syrup_short}}`) named on the cover and elsewhere: the Phase 2 Python API described here is **not** available in the historical CLI release. The document that names this commit is published after it and does not name itself.

**14.1 Profile.** The soil is a stack of layers of fixed thickness referenced to the evolving surface. When erosion or deposition moves the surface, each layer's water mass (volume) is preserved through the change of geometry, by translation, so a geometry change alone neither creates nor destroys water; roots translate with the soil (roots are not given plasticity here). The full MAPLE voxel-grid bottom is a fixed, flat, impermeable datum: there are no bedrock parameters and no bedrock pore water. A column with no soil above that datum has zero porous thickness and stores no water; a partially supported layer stores in proportion to its actual porous thickness; an open lower boundary applies only to a profile whose lowest layer ends strictly above the rock, and rock is impermeable.

**14.2 Hydraulic properties.** Saturation, saturated conductivity and the retention points may come from the Saxton and Rawls (2006) regressions applied to the mass-weighted texture, organic matter and bulk density of the actual MAPLE material. This is a published regression for fine earth, not a calibration, and unsupported inputs are refused rather than clamped. The properties are then used by the same bucket-type layer physics as Phase 1: field capacity triggers gravity movement, saturation limits storage, and adjacent layers exchange water by the exact pair relaxation of Section 13.4.3. Because the floating profile treats the moving soil with this simple field-capacity cascade, it is a declared approximation and not a full Richards-equation solution.

*Field capacity (current default, 2026-11-20).* The derived field capacity is the final, density-adjusted Saxton and Rawls (2006) volumetric water content at **33 kPa**, θ₃₃ (their Table 2 defines field capacity at 33 kPa; the content comes from their Table 1 equations 2 and 9). A measured final θ₃₃ supplied by the user replaces it, and an explicitly prescribed field capacity remains authoritative; field capacity is not set globally to 10 %. The earlier convention evaluated the content at 6 kPa (after Tietjen et al. 2009), by linear interpolation of the retention curve between θ₃₃ and saturation, or saturation when the air-entry suction is at least 6 kPa. That rule is **deprecated**: it exists only as the explicit method `field_capacity_method="tietjen_6kpa_deprecated"`, which issues one deprecation warning per call and reports a separately named output that always carries the true 6 kPa value (the 6 kPa value is never relabelled θ₃₃). The method is part of the recipe identity, so results of the two methods can never hash equal, and records made before the version tag are refused rather than migrated. The air-entry suction remains a retained strict input guard in the new mode but does not enter θ₃₃, the saturated conductivity or the fluxes. Historical fits retain their original setup and interpretation; the user kept the fitted exchange coefficient for later SR33 comparisons rather than requesting a refit. Changing the parameter does not itself remove stored water. Gravity acts at the next actual soil-water update or the event-boundary reconciliation of Section 14.4, with any bottom drainage recorded once. The lower field capacity also changes the fillable deficit in the existing Green–Ampt moisture feedback, while saturation still limits storage.

*Conductivity: Tietjen/EcoHyD K, not Saxton–Rawls Kᵤ.* The default conductivity law is that of the Tietjen-type descendants (Section 13.2): a representative unsaturated value Kᵤ is derived from the saturated conductivity and used to construct an effective within-layer K, and the interface K between neighbouring layers is the average of the neighbouring layer values (harmonic or geometric, as selected). In the JORN layer-1 field-comparison recipe (K_s = 120.7865 mm/h, θ₃₃ = 0.09746, saturation 0.46430) the intermediate representative value is 12.0886 mm/h, the effective within-layer K is 38.2117 mm/h and the interface K between the upper two layers is 38.0403 mm/h; 38.2117 is not repeated at every interface. These are formula examples of that recipe, not observed fluxes. The Saxton and Rawls (2006) moisture-dependent unsaturated conductivity (their equation 17, K = K_s(θ/θ_S)^(3 + 2/λ) with λ = 1/B from the 33 and 1500 kPa contents; 2.8×10⁻⁶ mm/h at θ = 0.10 and 0.81 mm/h at θ = 0.30 for that recipe) is a different, strongly moisture-dependent function; the user kept the Tietjen/EcoHyD K as the default, so the Saxton–Rawls form is an **unadopted comparison** only, with no new law and no refit. Because gravity above field capacity is the instantaneous bucket cascade, it is not limited by any unsaturated conductivity. Below field capacity the exchange keeps the Tietjen K and the donor-depth form D = d·K_ij·h_donor of Section 13.4.3.

*Parameters that stay distinct.* Saturated conductivity K_s, the Green–Ampt wetting-front suction, residual and saturation contents, and field capacity have distinct roles. The texture provider jointly estimates retention and K_s from explicit soil inputs; suction and residual moisture remain separately specified. An independently prescribed field capacity does not automatically recompute K_s or replace the specified wetting-front suction. The exchange coefficient d is **dimensionless** (it multiplies K_ij·h_donor; it is not an interface diffusivity with units). E multiplies potential soil-evaporation demand before moisture stress and water-supply limiting; the vegetation helper applies the evaporation share after the combined-loss cap (Section 13.4.4). The evaporation-stress normalization scale is specified independently and is not necessarily the wilting point or the field capacity.

**14.3 Infiltration.** Matrix infiltration is the persistent Green–Ampt law (Green and Ampt 1911) in the Tietjen-type arrangement (Tietjen et al. 2009, 2010), with vegetation entering before and after ponding as separately specified. Background and species-specific preferential infiltration share one supply/rate/capacity-limited water budget. The wetting history J and cumulative intake I belong to the water authority and persist through events and days; there is no automatic recovery or reset.

**14.4 Events and property refresh.** Properties are held constant during a transport event. At a genuinely completed event the properties of the columns touched by the exchange are refreshed (a gross-touched set), the water is reconciled once with the existing cascade on the new capacity, an open bottom exports excess once as explicit drainage and a closed bottom returns only the unavoidable excess to the surface (an internal transfer, leaving a pending recession). **Hydraulic rerouting is a separate decision**: it is triggered only by NET elevation change measured against the surface of the last actual routing build (MAPLE's trigger, currently 0.00075 m, comparison `>=`), so gross turnover alone never reroutes.

**14.5 Days.** A dry interevent day is a single 86400 s update; a wet interevent day uses short hydrology and evaporation fragments totalling exactly 86400 s, transpiration once at the end of the day, with the surface router carrying the standing water on the carried routing. Evaporation, transpiration and growth are off during wind, rain and recession and are never caught up. The nominal calendar day is kept distinct from the additional physical time of events. LEAF computes plant withdrawals; SYRUP checks supply, debits accepted amounts once and reports the result.

**14.6 Closure.** Water is accounted in cubic metres (depth times cell area over the actual porous geometry). Each day and event closes against MAPLE's floating-point roundoff bound: rain, internal transfers (soil to surface, preferential and matrix intake), drainage, outlet export, evaporation and transpiration are each debited once.

**14.7 Outputs and restart.** Every-N-day frames are diagnostic, are written after the audited daily close and are not restart files. Physical checkpoints (child, continued-event and the closed-boundary/closed-day file with an expected seal) are separate and are documented in the parameter reference.

**14.8 Limits.** No field validation; no calibration claim; texture regression is for fine earth; coarse or unmapped classes are not covered by the regression; large-catchment memory fit is untested; the whole-phase acceptance covers the bounded native APIs only (no full scheduled three-model simulation); *(Historical status: Phase 2.5 and Phase 3 were then later; Phase 2.5 is now accepted at a bounded scope, Section 15, and Phase 3 has progressed to the studies of Section 16, which are not validation.)*

Saxton, K.E. and Rawls, W.J. (2006). Soil water characteristic estimates by texture and organic matter for hydrologic solutions. Soil Science Society of America Journal 70(5), 1569–1578. https://doi.org/10.2136/sssaj2005.0117 (Green and Ampt 1911 and Tietjen et al. 2009, 2010 are in the layered-water references below.)

## 15. Phase 2.5: vegetation cover and roots in the water laws (accepted at a bounded scope)

This section records the formulation of the Phase 2.5 native Python components. They are accepted at a bounded scope by Root's separate receipt (`qualification/phase25_qualification.json`; 714 CPU and 37 actual-GPU tests on the exact source), and the source is published. It describes no command, no YAML key and no scheduler schema, and it does not alter Sections 13 and 14.

| Phase 2.5 identity ({{p25_edition_label}}) | Value |
|---|---|
| Status | {{p25_status}} |
| LEAF package (projection, compact helpers, catalog v2) | SHA-256 `{{p25_leaf_package_sha256}}`, {{p25_leaf_file_count}} files; external helper `benchmarks/spatial_mapping.py` SHA-256 `{{p25_leaf_external_helper_sha256}}` |
| LEAF source revision | commit {{p25_leaf_source_commit}}; branch {{p25_leaf_source_branch}} (published: {{p25_leaf_published}}) |
| Native MAPLE (historical 9f, pinned) | commit `{{p25_maple_native_commit}}`; package SHA-256 `{{p25_maple_native_package_sha256}}`, {{p25_maple_native_file_count}} files |
| Historical component compositions (intermediate development sources, not the current model) | cache `{{p25_cache_component_package_sha256}}`; lifecycle `{{p25_lifecycle_component_package_sha256}}`; held context `{{p25_held_context_component_package_sha256}}`; frames `{{p25_frames_component_package_sha256}}` |
| Accepted source | commit `{{p25_source_commit}}`, branch {{p25_source_branch}}; package `{{p25_syrup_package_sha256}}`, {{p25_package_file_count}} files; source manifest `{{p25_source_manifest_sha256}}`; whole-milestone acceptance `{{p25_whole_phase_acceptance_sha256}}` (published: {{p25_published}}) |

**15.1 Ownership.** LEAF owns the plants and their roots; SYRUP owns all physical water and the splash, sediment and routing laws; MAPLE owns the bed. LEAF supplies cell maps derived from individual plants; SYRUP never stores a plant population and LEAF never keeps a second soil-water store.

**15.2 Cover.** For species s and cell i, with the overlap area of every eligible plant footprint (a circle projected on the grid) summed, the species cover is

  f_s,i = min( Σ_p A_p,i / A_cell , 1 ),

and the total cover is min(Σ_s f_s,i, 1): species covers add and the sum is capped at one (an explicit rule chosen by the user in the style of MAHLERAN; capped species-cell and total counts are reported in the projection's diagnostics). No optical-porosity or canopy-density factor is applied. Eligibility depends on the use: rain
splash uses visible live and dead-standing canopies; evaporation shading uses visible live canopies only; the infiltration indices use live plants only (no dead-root enhancement is modelled). A fully buried canopy has no visible cover; a partially buried canopy keeps its projected footprint while it remains visible. Roots never define canopy cover.

**15.3 Matrix infiltration.** With fixed species root fractions ρ_s,l (top layer l = 1, summing to one, no plasticity),

  R1,i = Σ_s f_live,s,i · ρ_s,1 ,  g_i = (a1 + R1,i) / (a2 + R1,i),

where the sum runs over all live species (including a species whose receiving weights are all zero) and a1, a2 are explicit site controls with 0 ≤ a1 ≤ a2, a2 > 0. The form of g is that of the descendant source's `vegFunction` (reference coefficients 0.013 and 0.067, kept as a reference pair and never a default). The vegetation factor then enters the existing
Green–Ampt-type matrix law exactly once, with the placements of Section 13.4.1 (g multiplies the ponded contribution; the pre-ponding part is unscaled). There is no additional multiplier on conductivity or intake.

**15.4 Preferential infiltration.** For each enabled species (receiving vector not all zero) the contribution is c_s,i = f_live,s,i · Σ_{l ≥ 2} ρ_s,l. With the explicit background vector b, the species receiving weights u_s (raw species traits, distinct from the root fractions and normalised for allocation) and the explicit coefficient a3, the layer map of Section 13.4.2 is
g_l = a3 b_l + (1 − a3)/(1 + C) Σ_s c_s u_s,l with C = Σ c_s over enabled species. Background and vegetation share **one** hourly fraction and **one** intake cap, so neither spends the supply or the cap twice; an all-zero vector disables a species' contribution only. [0, 1, 1] of three layers sends equal shares to layers 2 and 3.

**15.5 Declared adaptations.** Tietjen, Zehe and Jeltsch (2009) and Tietjen et al. (2010) describe the two-layer parent model; this code follows later descendants of that hydrology (Section 13.2) and is Tietjen-inspired. The following are adaptations of this project and are not equations of those papers: the N-layer generalisation with explicit receiving weights; the per-individual live-plant projection
replacing a cover-weighted two-layer root sum; the split of live cover into R1 (top layer) and c_s (lower layers); add-and-cap cover; live-only infiltration and shading with live+dead splash; and the numerical forms already declared for Phase 1 and 2. No exact reproduction of a published model is claimed. The add-and-cap treatment of cover is a **user-selected adaptation** of this project (the user chose the explicit rule that species covers add and the total is capped at one, in the style of MAHLERAN's cell cover); it is declared as our choice and is not presented as the exact published MAHLERAN canopy union or aggregation. The scientific background of the splash and rain-impact laws it feeds is that already cited in Sections 5 and 8 (Wainwright et al. 2008 as the framework; Wischmeier and Smith 1958 and Brown and Foster 1987 for rain energy; Quansah 1981 and Torri et al. 1987 for splash detachment; Parsons et al. 2004 for the depth-attenuation convention); no additional external source is claimed for the add-and-cap rule itself.

**15.6 Zero-time application and authority.** A vegetation generation is applied to a genuinely completed lifecycle boundary in zero time. The water, the wetting history (rebound exactly to the new operator), the surface water and fluxes, the bed, the routing reference, physical time, the nominal cursor, the ledgers and the cold anchor are unchanged; only the matrix and preferential operators and one sealed vegetation record change, and the head is replaced last after every check
has passed. The binding's surface is compared with the authoritative current bed surface; a restored recipe keeps its recorded held surface and does not compare it with a later bed. The stable generation counter, recipe and parent recipe are distinct from the current column and operator identities, which are read from the actual holder (an ordinary property refresh keeps the held g and preferential law and changes the column and operator identities); the apply-time identities are kept
only as labelled history. A cached recipe is data: it can feed a law preparation and a held-context restore but can never apply a new live generation, which always needs an actual LEAF projection. Every pin (LEAF package, projection, source record, external helper, mask, surface) is an external expectation checked against the actually imported bytes; a recorded hash is an integrity check, not a trust or parent proof.

**15.7 Diagnostics and calendar.** Every-N-day frames are written after completed nominal days and carry, for each frame, the vegetation generation and the current law identities. They are diagnostics: not a checkpoint, they cannot restart a run and they prove no source or parent; a resume of an output directory checks manifests only. A nominal day is 86400 s of calendar, distinct from the physical time of an event; wind, rain and interevent intervals never overlap and evaporation,
transpiration and growth run only in interevent intervals (never during wind, rain or full recession, and without later catch-up), with the approved exception that a wet interevent day uses short hydrology fragments totalling 86400 s with transpiration and growth once at the day's end.

**15.8 Physical checkpoint of a vegetated head.** A vegetated head is restarted only from a physical file; a diagnostic frame or a water-free held context cannot restart it. The new file profiles are `maple-syrup-floating-lifecycle-checkpoint-vegetation/1` (CPU, held-context schema `/3`) and `/2-cuda` (held-context schema `/4`). They save a genuine complete boundary or a closed daily state that carries one vegetation generation, and nothing else: a pending storm, a recession or a day in progress is refused, never saved in a partial state.
The file holds the water, wetting history, bed, surface and routing of the child, the compact cached vegetation recipe and a closed manifest with the generation counter, the recipe identities and the apply-time ids. It holds no plants, no `PlantSession`, no projection, no every-N output cadence and no scheduler, biology or wind state. Old lifecycle profiles stay strict and refuse these files, and these refuse them; nothing is migrated.
Loading is done by a fresh process from the files, the static case, the caller's event recipe and pins that the caller supplies from outside: the sealed manifest digest returned by the save, the expected identity, and the actual LEAF package and helper hashes. The cached recipe is re-derived through LEAF's public helpers, the law identities are recomputed on the restored column and compared with the child's, and the head is installed last. The restored record is labelled cached-derived, keeps its generation counter and recipe id, and is not a new live generation: a later new generation needs a genuine LEAF projection.
Refusals of the older checkpoint families are re-typed as the profile's own error class; native memory errors pass through by class. Root's receipt records, on the exact accepted source, 63 CPU tests passed (10 GPU definitions skipped there) for this checkpoint suite and, on the physical GPU, 10 passed for the checkpoint definitions including fresh-process continuations (Dense and Windowed). The seven-day run with an every-N output of 3 days, a generation change from 1 to 2 and a closed-day-5 save and fresh load ran on CPU in a separate interpreter, using real published dry, non-growing LEAF days (not a growth experiment); on the GPU the physical continuation and the output and lifecycle compositions were checked as separate components, and a single GPU day-5 experiment was not run. The historical apply-time ids are carried sealed and are not re-derived on load. The accepted source identity (`{{p25_syrup_package_sha256}}`) names the tested source; the identity-only source lock used in verification claims no acceptance by itself, and the acceptance is the separate receipt.

**15.9 Backends, evidence and limits.** CPU NumPy and Numba and CUDA, Dense and published Windowed, were exercised on small fixtures (component records by Root); memory models are declared payload arithmetic. No field validation, catchment-scale fit, scheduled three-model run, general repeated-storm wetting-history recovery or physical checkpoint of a pending storm, recession or in-flight day is claimed; a component test is not a coupled acceptance. Wind: main `953e6fd` added the non-vegetated Dense NumPy wind handoff WH1, an existing interface that carries soil water and wetting history for a head without vegetation and is qualified; a vegetation-bound boundary is refused by it with an explicit error, and a positive vegetation-aware wind carry, GPU wind, Windowed wind and a scheduled three-model run are not qualified. The authoritative status page is
`qualification/phase25_vegetation.md`.

## 16. Phase 3: observed shallow-profile studies (current progress, not validation)

*Status 2026-11-30. Section 14 and the Phase 3 plan (`docs/subsurface_hydrology/phase3_validation_plan.md`, dated 2026-11-14) described Phase 3 as a plan. The work has since run on the native column. Its results are summarized here with the limits that apply to every one of them.*

**16.1 Design.** The observations are the NEON shallow soil-water-content product (DP1.00094.001, RELEASE-2026, files and corrected-depth table frozen) at JORN plot 4 (sensors at 5.8, 15.8 and 25.8 cm) and MOAB plot 2 (5.5, 15.5 and 25.5 cm). The column has three 10 cm layers with an open lower boundary above bedrock that was not observed, gravity on, the Hargreaves PET from observed **air** temperature (never soil temperature), and the texture-derived properties of Section 14.2. The dry-window studies use rain-free windows (JORN windows A and B, MOAB window C) with transpiration off, E = 1, and score changes from the first observation with one fixed offset per window and sensor (the offset never enters the physical water); there are 53 valid post-initial observations (39 at JORN, 14 at MOAB), each with equal weight. The 160-day JORN study drives the column with the observed January to June 2024 rain.

**16.2 Dry-window calibrations.** Every dry window was used for fitting, so each result below is a **mechanism diagnostic, not a held-out test**.

| Study | Fitted | Result | Reference score |
|---|---|---|---|
| Single evaporation-stress threshold, d = 0.05 | stress θ* | θ* = 0.2172, pooled RMSE of changes 0.912 percentage points (pt) | zero-change baseline 0.886 pt: the fit is worse than doing nothing |
| Same, d = 0 (diagnostic) | stress | θ* = 0.2064, 0.389 pt | |
| Joint d and stress (one common pair, harmonic interface K) | d and θ* | d = 0.001024 (dimensionless), θ* = 20.171 vol. %, 0.380 pt | modestly better than d = 0 (about 2.4 % less RMSE); not shown to be a significant positive diffusion; JORN window A slightly worse than at d = 0 |

The stress threshold is an empirical normalization scale of the evaporation stress multiplier (Section 13.4.4), not the measured wilting point and not a retention at 1500 kPa. No physical diffusivity is inferred: d multiplies K_ij·h_donor and is a model coefficient. These fits were made under the previous (6 kPa) field-capacity convention with soil below field capacity throughout, so they do not test gravity drainage and are not re-derived under SR33.

**16.3 JORN case preset versus model default.** After the 160-day comparisons the user selected, by visual preference, a JORN case-level preset (`cases/subsurface_validation/jorn_defaults.json`): field capacity 0.10 in all three layers, evaporation stress 0.30255 (1.5 × 0.2017), E = 1, d = 0.0010239461376024856 (the earlier joint fit, not refitted) and harmonic 1× SR33 Ks-derived interface K. This is a choice for future JORN runs. It is not a new calibration, not a global default and not a MOAB default; MOAB keeps its own SR33-derived properties. A fixed-value comparison on the dry windows shows the trade-off: the pooled aligned RMSE of the upper two JORN layers falls from 0.424 to 0.275 pt at the higher stress (window A improves, B is slightly worse), while the upper-two MOAB error rises from 0.487 to 1.138 pt. These are comparisons of fixed values, not refits, and no universality is claimed. Field capacity cannot be inferred from these below-field-capacity dry windows. The model-versus-sensor wetting discrepancy of the 20–30 cm layer at the January 2024 storm is **deferred by the user**: the outputs and measurements are retained and no sensor, wetting-front or support investigation, data removal or refit has followed.

**16.4 The 160-day JORN rain comparisons.** The 160-day column (observed rain, matrix infiltration, open bottom, evaporation, no transpiration) was run with the earlier high field capacity (about 39.8 vol. %) and then with the SR33 field capacity (about 10 vol. %) at all-K/Ks multipliers 0.5, 1, 2 and 4. Against 282 sensor values the pooled aligned RMSE is 1.049 pt for the old field capacity at 1× (no-change reference 1.799 pt) and 2.750, 2.273, 1.671 and 1.200 pt for the new field capacity at the four multipliers: the new field capacity removes the surface over-wetting but the pooled fit is worse, and the deep layer is now too wet. The earlier d and stress were fitted under the old field capacity, so this comparison shows the effect of changing only the retention. Gravity transfers above field capacity are not rate-limited (Section 14.2). No multiplier or refit is adopted.

**16.5 Limits.** No independent held-out field validation; two single-month windows plus one January to June record cannot constrain soil hydraulic properties; the reported expanded sensor uncertainty (0.2135 m³ m⁻³) is retained as supplied; MOAB has no measured soil texture; the studies are single-column (1 m²) CPU runs with no vegetation, wind, bed or catchment. A driver-state reconstruction is not a production checkpoint. Phase 3 therefore remains an evidence-gathering and sensitivity exercise.

## 17. Completion limits: the small closed-pond case, and the coupling exercise

*Status 2026-11-30. This section describes an open qualification item. It is documentation of recorded test evidence (`docs/subsurface_hydrology/sr33_default/qualification.md`, the Root task notes of `sr33_default_20261120` and `tests/phase2_floating_checkpoint/test_terminal.py`); no new model run was made for this edition.*

**17.1 What completion requires.** A pond event is complete only when the water is genuinely quiet: rain is off and, over a hold time, every accepted step has a per-step maximum unit discharge not above the gate (default 1×10⁻¹⁰ m² s⁻¹) and a cumulative depth change below its bound (default 1×10⁻⁸ m), alongside the excess-water, outlet-flow and sediment conditions described earlier. The general default hold is 60 s. Only then does the terminal settlement deposit the mobile sediment through the MAPLE bed. A change of bed elevation or properties by that deposit can wake the flow, so a second recession must again actually reach quiet; the run is never forced to completion and never ended by its time cap. A tiny residual flow is not a mass-conservation failure, and standing pond water may remain at genuine rest.

**17.2 The case.** The fixture is a 3×5 closed basin with 0.1 kg of mobile sediment at the central cell, no rain and no evaporation or transpiration during the recession. In its **original communicating** form three central cells are wet. Recorded evidence:

- At the earlier initial saturation of 0.999999, the original geometry is not quiet at 60 s under SR33 (maximum unit discharge 2.234×10⁻⁹ m² s⁻¹, above the 1×10⁻¹⁰ gate), so quiet is not certified within that 60 s window and settlement is refused with a typed error that leaves the accepted state unchanged. This first-quiet failure is distinct from the next one.
- In an archival diagnostic of the communicating lake, after a terminal deposit the surface-depth oscillations (about ±5×10⁻⁷ m, unit discharge about 1×10⁻⁷ m² s⁻¹) were not damped within 4800 s. A slow post-deposit infiltration that refilled a pore deficit at the deposit cell (an approximately 3.2% deficit relative to layer-0 saturation storage at the deposit cell, against 0.8% in the earlier baseline; these are pore-filling deficits, not unaccounted water losses) was observed, but it is **not established as the cause**.
- No coding bug and no cause have been confirmed.

The passing fixture used by the checkpoint and completion tests is a test-scope correction: the two bed cells next to the centre are raised (to an elevation of 0.14 m) so that exactly **one** cell is wet, and the initial saturation is the largest double below one (`nextafter(1, 0)`). The load, classes and configured nominal soil profile are retained, while the changed bed geometry changes the supported physical state. Both unit-fixture versions explicitly use a 1 s quiet hold and `deposit_mobile_at_flow_end=True`; the general policy defaults are a 60 s hold and no automatic terminal deposit. The replacement did not change the discharge/depth gates, event code or conservation tolerances. With it the first quiet is reached at about 3 s and, after the terminal deposit, the second recession reaches quiet at about 125 s, inside a 600 s test window that is asserted not to be the cap. The original communicating geometry remains in the suite as a **negative control**: under its specified initial state, the current implementation remains not quiet at 60 s and refuses settlement without changing accepted state. A separate test of a genuine second deposit after real rain with splash uses an explicitly **looser, labelled test policy** (unit discharge 1×10⁻⁶ m² s⁻¹, depth change 1×10⁻⁶ m); that is not a default.

**17.3 What this does and does not say.** The one-wet-cell result does **not** fix or qualify the original three-wet-cell case; no damping, tolerance or gate was changed. It records that completion of a communicating closed pond after a bed-changing deposit is an open surface-hydraulic item. The two symptoms need different explicit initial states in the test builder of `tests/phase2_floating_checkpoint/test_terminal.py`. `lake(tmp, backend, windowed, communicating=True, saturation=0.999999)` identifies the first-quiet refusal. For the post-deposit diagnostic, use `communicating=True, saturation=float(np.nextafter(1.0, 0.0))`, establish the first quiet state, perform the actual terminal settlement, and then examine the second recession. The first recipe cannot reach that settlement in its 60 s window and therefore cannot reproduce the second symptom by itself. These are controlled engineering fixtures, not recommended field initial conditions. Do not run the archival `diag*.py` scripts casually: the builder defaults changed after their recorded runs, so a bare call no longer reproduces their geometry.

**17.4 The rain–wind–rain exercise.** MASY is currently testing a rain–wind–rain case, with SYRUP water and MAPLE bed and wind through their native adapters, no overlapping intervals and no evaporation, transpiration or growth during wind, rain or recession. The user regards this as a sufficient *present* coupling exercise. It is recorded as a status, not a passed acceptance or a request for another coupled campaign. The user statement does not establish that live LEAF plants participate in this particular case. The runtime reconciliation of 2026-11-30 does not constitute a coupled or whole-catchment acceptance.

**17.5 Current bounded result for the implicit-pressure option (2026-12-03).** The 2026-11-30 statements above remain the historical record for the default local-inertial control. In the separate qualification of the implicit-pressure option (earlier 188-file source), the four original Dense communicating-pond controls completed at 159.75, 279.75, 169.75 and 125 s with the original quiet gates unchanged. This is a bounded result for those controls only. It is not a universal completion claim, it does not fix the default local-inertial case, and Windowed storage is not supported. No climate or vegetation physics changed. Public results of the three options are summarized in `docs/pond_comparison_results.md`.

## 18. Open items and this edition

Open scientific and engineering items: (1) genuine general repeated-storm Green–Ampt drying recovery (history is retained, only controlled explicit resets exist); (2) the communicating closed-pond completion case of Section 17; (3) independent held-out field validation; (4) measured current CPU/GPU, storage and end-to-end scale; (5) the remaining legacy irregular-mask walk discrepancy of the surface reproduction, handled separately; (6) optimization of the bin count (deferred); (7) a more thorough PET treatment (optional, future). Resolved choices (floating profile, wet interevent sub-steps, SR33 field capacity, Tietjen K) are not reopened.

*Edition record.* This is the separately versioned current-methods edition of 2026-12-03, built from `model_structure_and_physics_20261203.md` by `build_current_methods_20261203.py` with `current_methods_metadata_20261203.json`. The previous current-methods edition of 2026-11-30 is preserved as `SYRUP_Model_Structure_and_Physics_current_methods_20261130.docx` with its own build record. The CLI User Guide, the companion archive `SYRUP_Manuals_and_Examples.zip` and their build and qualification records remain the 14 November 2026 edition. A practical guide for the parameter file is the separate document `SYRUP_Pond_Parameter_File_Guide.docx`. The release markers (for example the C1 and Phase 2.5 identities) that appear in Sections 13 to 15 are resolved from the frozen 14 November metadata and are historical.

## References and source availability

Author–year citations identify scientific origins and numerical-method precedents. Source records identify the exact implemented variants, fitted constants and project-specific choices. A reference to an empirical relationship does not establish its calibration for a new terrain, grain-size range or hydraulic regime. Some older papers are subscription-access; where a source attribution could be checked only through reference-code comments and bibliographic records, that limit is retained below rather than asserting that every original coefficient was independently recovered from the paper.

### Scientific references

de Almeida, G.A.M., Bates, P., Freer, J.E. and Souvignet, M. (2012). Improving the stability of a simple formulation of the shallow water equations for 2-D flood modeling. Water Resources Research, 48, W05528. https://doi.org/10.1029/2011WR011570

Casulli, V. (2009). A high-resolution wetting and drying algorithm for free-surface hydrodynamics. International Journal for Numerical Methods in Fluids, 60, 391–408. https://doi.org/10.1002/fld.1896

de Almeida, G.A.M. and Bates, P. (2013). Applicability of the local inertial approximation of the shallow water equations to flood modeling. Water Resources Research, 49, 4833–4844. https://doi.org/10.1002/wrcr.20366

Anderson, R.S. (1987). Eolian sediment transport as a stochastic process: The effects of a fluctuating wind on particle trajectories. The Journal of Geology, 95(4), 497–512. https://doi.org/10.1086/629145 . Trajectory-model ancestor identified by MAHLERAN; not the source of the exact suspended-distance regression coefficients printed here.

Bagnold, R.A. (1980). An empirical correlation of bedload transport rates in flumes and natural rivers. Proceedings of the Royal Society of London A, 372, 453–473. https://doi.org/10.1098/rspa.1980.0122 . Cited explicitly in MAHLERAN for threshold/density scaling; the mixed-unit logarithm is a code convention.

Bates, P.D., Horritt, M.S. and Fewtrell, T.J. (2010). A simple inertial formulation of the shallow water equations for efficient two-dimensional flood inundation modelling. Journal of Hydrology, 387, 33–45. https://doi.org/10.1016/j.jhydrol.2010.03.027

Brown, L.C. and Foster, G.R. (1987). Storm erosivity using idealized intensity distributions. Transactions of the ASAE, 30(2), 379–386. https://doi.org/10.13031/2013.31957 . Uncovered exponential rain-energy relationship; not the literal vegetation precedence.

Crank, J. and Nicolson, P. (1947). A practical method for numerical evaluation of solutions of partial differential equations of the heat-conduction type. Proceedings of the Cambridge Philosophical Society, 43(1), 50–67. https://doi.org/10.1017/S0305004100023197

Dijkstra, E.W. (1959). A note on two problems in connexion with graphs. Numerische Mathematik, 1, 269–271. https://doi.org/10.1007/BF01386390

Hassan, M.A., Church, M. and Schick, A.P. (1991). Distance of movement of coarse particles in gravel bed streams. Water Resources Research, 27(4), 503–511. https://doi.org/10.1029/90WR02762 . MAHLERAN attributes its distance expression to equation 2b; this equation-level attribution is retained from source comments, not independently rederived from full paper text.

Hassan, M.A., Church, M. and Ashworth, P.J. (1992). Virtual rate and mean distance of travel of individual clasts in gravel-bed channels. Earth Surface Processes and Landforms, 17, 617–627. https://doi.org/10.1002/esp.3290170607 . MAHLERAN attributes the virtual-rate regression to equation 5; source comments specify the implemented regression choice.

Hirano, M. (1971). River-bed degradation with armoring. Proceedings of the Japan Society of Civil Engineers, 195, 55–65. In Japanese. https://doi.org/10.2208/jscej1969.1971.195_55

Kirstetter, G., Hu, J., Delestre, O., Darboux, F., Lagrée, P.-Y., Popinet, S., Fullana, J.-M. and Josserand, C. (2016). Modeling rain-driven overland flow: Empirical versus analytical friction terms in the shallow water approximation. Journal of Hydrology, 536, 1–9. https://doi.org/10.1016/j.jhydrol.2016.02.022 . Author manuscript: https://arxiv.org/abs/1609.04711 . Equation 10 supplies the Darcy–Weisbach friction slope; SYRUP does not adopt the paper's entire solver or Reynolds-dependent friction prescription.

Parsons, A.J., Stromberg, S.G.L. and Greener, M. (1998). Sediment-transport competence of rain-impacted interrill overland flow. Earth Surface Processes and Landforms, 23(4), 365–375. https://doi.org/10.1002/%28SICI%291096-9837%28199804%2923:4%3C365::AID-ESP851%3E3.0.CO;2-6 . Experimental basis cited by MAHLERAN for its diffuse relationships; the adjacent reanalysis comment does not establish the derivation of the implemented distance coefficients.

Parsons, A.J., Wainwright, J., Powell, D.M., Kaduk, J. and Brazier, R.E. (2004). A conceptual model for determining soil erosion by water. Earth Surface Processes and Landforms, 29, 1293–1302. https://doi.org/10.1002/esp.1096 . Cited in MAHLERAN's attenuation comment for its parameter/depth convention; exact implementation remains source-defined.

Quansah, C. (1981). The effect of soil type, slope, rain intensity and their interactions on splash detachment and transport. Journal of Soil Science, 32(2), 215–224. https://doi.org/10.1111/j.1365-2389.1981.tb01701.x . Experimental power-law basis; MAHLERAN's rescaling and class caps are stated separately.

Savat, J. and Poesen, J. (1981). Detachment and transportation of loose sediments by raindrop splash. Part I: The calculation of absolute data on detachability and transportability. Catena, 8(1), 1–17. https://doi.org/10.1016/S0341-8162%2881%2980001-X

Smith, R.E. and Parlange, J.-Y. (1978). A parameter-efficient hydrologic infiltration model. Water Resources Research, 14(3), 533–538. https://doi.org/10.1029/WR014i003p00533 . Infiltration-theory basis; retained soil water in equation (3) is MAHLERAN's adaptation.

Stone, J.J., Paige, G.B. and Hawkins, R.H. (2008). Rainfall intensity-dependent infiltration rates on rangeland rainfall simulator plots. Transactions of the ASABE, 51(1), 45–53. https://doi.org/10.13031/2013.24226 . Equation 2 documents and tests the Hawkins-type exponential effective infiltration rate. Author copy: https://www.tucson.ars.ag.gov/unit/publications/PDFfiles/1808.pdf . The pavement–λ regression remains MAHLERAN-specific.

Strang, G. (1968). On the construction and comparison of difference schemes. SIAM Journal on Numerical Analysis, 5(3), 506–517. https://doi.org/10.1137/0705041

Torri, D., Sfalanga, M. and Del Sette, M. (1987). Splash detachment: Runoff depth and soil cohesion. Catena, 14(1–3), 149–155. https://doi.org/10.1016/S0341-8162%2887%2980013-9

van Rijn, L.C. (1984). Sediment transport, Part II: Suspended load transport. Journal of Hydraulic Engineering, 110(11), 1613–1641. https://doi.org/10.1061/%28ASCE%290733-9429%281984%29110:11%281613%29 . Suspension criterion; the default extra subtraction in D* is not assigned to this paper.

Wainwright, J. and Parsons, A.J. (2002). The effect of temporal variations in rainfall on scale dependency in runoff coefficients. Water Resources Research, 38(12), 1271. https://doi.org/10.1029/2000WR000188

Wainwright, J., Parsons, A.J. and Abrahams, A.D. (1999). Rainfall energy under creosotebush. Journal of Arid Environments, 43(2), 111–120. https://doi.org/10.1006/jare.1999.0540

Wainwright, J., Parsons, A.J., Müller, E.N., Brazier, R.E., Powell, D.M. and Fenti, B. (2008). A transport-distance approach to scaling erosion rates: 1. Background and model development. Earth Surface Processes and Landforms, 33(5), 813–826. https://doi.org/10.1002/esp.1624 . Scientific framework for MAHLERAN; exact variants in this account follow the pinned implementations.

Wischmeier, W.H. and Smith, D.D. (1958). Rainfall energy and its relationship to soil loss. Transactions, American Geophysical Union, 39(2), 285–291. https://doi.org/10.1029/TR039i002p00285

Wu, F.-C. and Lin, Y.-C. (2002). Pickup probability of sediment under log-normal velocity distribution. Journal of Hydraulic Engineering, 128(4), 438–442. https://doi.org/10.1061/%28ASCE%290733-9429%282002%29128:4%28438%29 . Equation 7 is the specific probability approximation used in equation (8) here.

### Layered-water references (Section 13)

Allen, R.G., Pereira, L.S., Raes, D. and Smith, M. (1998). Crop evapotranspiration — Guidelines for computing crop water requirements. FAO Irrigation and Drainage Paper 56. Food and Agriculture Organization of the United Nations, Rome. https://www.fao.org/4/x0490e/x0490e07.htm

Green, W.H. and Ampt, G.A. (1911). Studies on soil physics. The Journal of Agricultural Science 4(1), 1–24. https://doi.org/10.1017/S0021859600001441

Hargreaves, G.H. and Samani, Z.A. (1985). Reference crop evapotranspiration from temperature. Applied Engineering in Agriculture 1(2), 96–99. https://doi.org/10.13031/2013.26773

Tietjen, B., Zehe, E. and Jeltsch, F. (2009). Simulating plant water availability in dry lands under climate change: A generic model of two soil layers. Water Resources Research 45, W01418. https://doi.org/10.1029/2007WR006589

Tietjen, B., Jeltsch, F., Zehe, E., Classen, N., Groengroeft, A., Schiffers, K. and Oldeland, J. (2010). Effects of climate change on the coupled dynamics of water and vegetation in drylands. Ecohydrology 3(2), 226–237. https://doi.org/10.1002/eco.70

Software and data used as reference sources for the layered-water part (descendants of the Tietjen hydrology, not verified original releases): Baldauf, Cantón and Tietjen (2023) EcoHyD biocrust extension, GitHub repository `selinaZitrone/Baldauf_et_al_Biocrust_Ecohydrology`, commit 80b10e6b6b82ad16e9fd41a31901cc3157d880e9; Irob et al., Dryad datasets https://doi.org/10.5061/dryad.4j0zpc8gn and https://doi.org/10.5061/dryad.ngf1vhj1t.

Attributions that appear only in comments of the downloaded source (Hargreaves 1974; Maidment, *Handbook of Hydrology*; Peschke in Dyck and Peschke 1989; Shevenell 1999) are cited in the text as the source's attributions only; no bibliographic entries are given for them. The reference metadata above is publication metadata; it does not verify any formula.

### Pinned implementation sources

SYRUP (2026). Committed source d05d8c6c66d9fd2969c007681916254e8d1c2c7c. https://github.com/gregokin/SYRUP/tree/d05d8c6c66d9fd2969c007681916254e8d1c2c7c . Includes `sediment_physics.py`, `infiltration.py`, directed and local-inertial hydraulics, characteristic transport, splash, bed transactions, checkpoints, recipes and tests. Section 12.4 maps methods to files. No separate peer-reviewed validation publication is asserted for SYRUP's new numerical and coupling choices.

MAPLE (2026). Committed source 39bcf79e1e67b6ed960f78a923ddfedf1d173e68. https://github.com/gregokin/MAPLE/tree/39bcf79e1e67b6ed960f78a923ddfedf1d173e68 . Native sediment/storage authority; finite inventory, availability and publication/restart rules. Do not substitute an unrelated PyPI package with the same name.

Subsurface release sources (Section 13). SYRUP commit {{syrup_commit}} (branch {{syrup_branch}}; layered-water source package SHA-256 `{{syrup_water_package_sha256}}`); LEAF commit {{leaf_commit}} (package SHA-256 `{{leaf_package_sha256}}`); native MAPLE commit {{maple_native_commit}} (historical, explicitly pinned; package SHA-256 `{{maple_native_package_sha256}}`); scheduler MASY commit {{masy_commit}} (package SHA-256 `{{masy_package_sha256}}`).

MAHLERAN 1.2.3. Legacy reference source: storm control, `infilt.for`, `route_water.for`, `route_sediment_xml.f90`, `raindrop_detachment.for`, `flow_detachment.for`, `diffuse_flow_transport.for`, `conc_flow_transport.for`, `suspended_transport.for`, `flow_distrib.for` and `splash_transport.for`. This locally supplied implementation, including its inline scientific attributions, is distinct from the 2008 paper. Exact run XML, input rasters and applied-forcing captures must be supplied separately and hashed; they are not replaced by this narrative.
