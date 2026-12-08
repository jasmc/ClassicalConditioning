# Conditioning notes from the author, 7 December 2026

The date identifies when the notes were collected here. Their original dates and sequence are uncertain. The first two attachments overlap, with wording, ordering and typography reminders worth preserving. The third mixes proposed experiments, objections, literature excerpts, copied suggestions and ideas explicitly marked “Do not do these”. The source section keeps the three versions individually. The message accompanying them is transcribed below with spacing consolidated.

## How the notes fit the paper

| Scientific question | Current home and interpretation |
|---|---|
| Can a reader trace a plotted fish back to its recording? | [Plan 01](../01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md) now connects the workbook, actual protocol, per-fish output and plotted IDs. [Plan 02](../02_DISCARDING_AND_COHORT_IMPLEMENTATION.md) owns the author-reviewed exclusion and assignment decisions. A missing measurement, a contaminated control trial and an excluded fish each change a different denominator. |
| What does vigor measure? | “SV” likely means scaled vigor given the column used in the [individual](../../legacy/scripts/1_Preprocessing_IndividualFishPlotting_ProtocolPlotting_Discarding.py) and [grouping](../../legacy/scripts/3_FishGrouping.py) scripts. “Simplified vigor” could mean something else. Relate raw angle, angular speed and within-bout vigor to the [selected definitions](../../docs/paper/decisions.md). Bout probability asks how often a fish moves. Conditional vigor asks how strongly it moves when a bout supplies data. |
| What belongs in each figure? | Figure 1 introduces the assay and illustrative fish. Figure 2 owns the paired versus matched unpaired population comparison. Figure 3 owns individual heterogeneity and classifier validation. The old “Fig. 3” question about timing belongs with Figure 4. The example fish can be highlighted in later plots using acquisition IDs. Their selection as illustrations cannot establish a learner fraction. See the [figure index](../../docs/paper/figures/README.md), [Figure 3 learning notes](../../docs/paper/figures/figure-03/learning-notes.md) and [Plan 07](../07_FIGURE_BUILD_TOOLS.md). |
| Did the controls implement the intended contingency? | [Plan 01](../01_PAPER_INPUT_VALIDATION_AND_REPRODUCIBILITY.md) already covers schedule histograms, actual event logs, generator constraints and schedule reuse. A histogram can expose accidental pairing. Establishing agreement with the intended randomization requires knowing what the protocol generator allowed. The [existing informativeness note](../backlog/Informativeness) treats the separate question of how the CS changes the expected waiting time to a US. |
| Does suppression track the expected US time? | [Plan 05](../05_FIGURE_4_CR_PROFILES.md) and [its pooling subplan](../05.1_FIGURE_4_BOUT_AVAILABILITY_AND_POOLING.md) already distinguish measured from expected US times. Catch and Test trials can reveal persistence after omission. A paired post-US trace includes the direct response to the pulse. Pre-Train offers a reference. CS offset, trace interval and elapsed trial time can be confounded. A return toward baseline is an observable behavioral change. What a fish “assumes” requires an additional inference. |
| What sources would make the experiment reproducible? | [Plan 08](../08_FIRST_RELEASE_FIGURES_1_TO_4.md) now includes acquisition firmware, protocol makers, analysis code and geometry/calibration records. [Plan 09](../09_SUPPLEMENTARY_FIGURES.md) owns proposed supporting displays, including raw US-aligned vigor by pulse class and swimming prevalence with tracking coverage. |

## Questions worth retaining alongside the plans

- **Pooling and trial blocks.** “Similar trace” could mean the same nominal gap, the same cue duration and motion, the same actual pairing schedule, or the same comparison eligibility. Recover the experiment and acquisition IDs, including shared controls, before combining sources. Pooling can improve precision. It cannot improve the original temporal sampling resolution. “Show original exp.” could mean the early moving-CS experiment, an example session or the original protocol schematic. The source does not settle it.
- **Train slopes and uncertainty.** A condition difference in mean normalized vigor during Train can coexist with parallel slopes. Estimate the contrast that represents acquisition and track changing availability across trials. “Use the median” and “mean and SEM” can both make sense at different levels. Specify the within-fish summary and between-fish uncertainty. A boxplot, a standard error and a confidence interval each need an explicit legend. See [Plan 06](../06_ANALYSIS_AND_STATISTICS.md).
- **Small-sample robustness.** The 15 → 14 → smaller subsets idea could concern retention of significance, stability of an estimate, or a comparison with the full sample. A subset shares fish with the full sample. Treating the two as independent groups would misstate uncertainty. The proposed 75% threshold and the meaning of “shuffle” need clarification. Prospective power is a different design question.
- **Choosing response windows.** Timepoint plots can reveal candidate windows. Selecting a window on the same contrast that will be tested makes its apparent precision difficult to interpret. Use the existing [December decision for the CR/baseline ratio](../../docs/paper/decisions.md) within its stated scope. A trace-interval-only question or an expected-US-aligned plot has its own outcome and window.
- **Selection and validation.** Time of day, age, batch and setup might travel together. Checking whether more fish learn in the morning first requires a defensible learner definition and usable timestamps. Screenshots can explain an example or flag a tracking error. A classifier needs independent evaluation. Likewise, excluding poorly extinguished fish from session two would select on behavior and change the long-term memory question.
- **Tail dynamics.** The 260-degree question needs the original angle convention, wrapping and tracked points before interpreting an apparent extreme. Autocorrelation of movement can reflect within-bout periodicity as well as spacing between bouts. Compare it with measured bout-onset intervals. Keep the 70-ms standard-deviation idea, no-bout noise estimate, cloud plots, tail animations, log transforms and superlets as candidate diagnostics. A log transform needs a defined rule for zero and missing observations. [Tail-mechanism backlog](../backlog/10_TAIL_MECHANISTIC_ANALYSES.md)
- **Experiment inventory.** The two lists span early moving-CS experiments, static Delay, fixed and increasing Trace, MK-801, massed/spaced long-term memory and two partial-reinforcement designs. Matching total US exposure changes which explanation the partial-reinforcement comparison can address. Increasing trace also confounds gap length with progress through training. The inventory identifies designs worth locating. Dataset availability, completion, timing and eligibility need separate evidence.
- **Aversiveness and behavioral language.** UV without optovin tests a component of the assay. A choice, escape or closed-loop place task asks whether a fish acts to reduce exposure. A tail response or reduced vigor alone does not demonstrate aversion, freezing or a particular neural mechanism. “No CS”, “no US”, vehicle, UV alone and optovin alone address different alternatives. Preserve both the objections and the candidate controls.
- **Imaging and mechanistic ideas.** Masked background estimates, plane identity, displacement, stimulus synchronization and unexpected UV concern data quality. The proposed 7 µm threshold needs a relation to plane spacing and the intended measurement. Imaging forebrain versus whole brain, pallial interventions, cell-type markers, activity mapping, pharmacology and perturbation during the trace interval ask new biological questions. Literature excerpts and copied drug suggestions in attachment 3 are historical leads with unverified attribution or specificity. A difference between Delay and Trace after an intervention would also require an interpretable sensory and motor comparison. [Imaging backlog](../backlog/11_BEHAVIOR_IMAGING_INTEGRATION.md)
- **Other later directions.** Savings, renewal, discrimination, generalization, CS extension, variable US timing, physiological readouts and SCAPE calibration are retained below. Each needs its own outcome or apparatus decision before becoming implementation work. The old list does not establish that equipment, datasets or experiments exist.

The most informative missing details are the first known block mismatch, the individual and grouped SV plots being compared, the intended 15-fish contrast, the identities of weak/strong pulses, and locatable references for Alfonso’s method, Mike’s 16 March 2022 suggestion, Meghan’s paper and Tom’s code or animation.

## Notes pasted directly into the message

```text
Issue when identifying blocks of trials
Confirm discarding fish
Confirm discarded fish
Correct SV in all single fish (use what is done for joined fish)

LMEs:
NV of control fish will naturally be (at the population level) higher than the test conditions during Train. But analyzing the learning slopes with LMEs accounts for this.

For the paper:
Highlight in all plots with single fish the example fish shown at the beginning. Say their ages.
Say what the gray bars indicate in the plots (division of exp. phases)
Indicate p-values in the captions
Provide code: Arduino, Analysis

Preprocessing
Analyze single fish protocols
    Check number of fish in protocol plots vs pkl
Plot single fish data
    Check number of fish in data plots vs pkl
    Look for misaligned data
    Look for mislabeled data
Check the Excel spreadsheets with the report of the exp.
Discard fish
    Write down how this was done
Join all fish per condition
Analyze protocols of pooled data

What for Fig. 1
Sup. Fig. 1 using simplified vigor
Define learning criteria
Show original exp.
Preprocess every fish
? Which fish to include? Double check

FIGURE 1
Learners vs non-learners
Calculate success rate
How to classify learners?
More learners in the morning?
How learners look like? Check print screens
Calculate contingency, after reading "Temporal maps and informativeness in associative learning"
Filipe's suggestion's about Gallistel papers (calculate informativeness per trial)
Check Gallistel's new work

FIGURE 2
Which datasets to merge?
CONFIRM THE NUMBER OF FISH USED IN EACH PLOT
Heatmaps pooled data
    Heatmap with fraction of fish swimming in each time bin
    Try other ways to do the heatmaps
Also show heatmap of US aligned data for all (weak and strong) US. And raw vigor
LME vs Alfonso's method
Plots with SEM
Understand SEM
Scatter plot with mean and SEM per session. Use the median
How many degrees of freedom when calculating SEM?
SEM in boxplot
Scatter plot with mean and SEM
General mixed-model effect
Apply statistical method suggested by Mike on 20220316
How do they analyze data in Meghan's paper
How are spikes usually analyzed

FIGURE 3
Expectation of US
Do fish learn the expected time at which the US starts? Do fish “assume” that once the expected time of the US onset passes and the US is omitted no US will be shown in that trial? For how long does the fish expect the US?
Align data to US
Do not calculate Normalized Vigor for US-aligned data
    Plot control CS- and US-aligned data overlayed with delay and trace

Sup. FIGUREs
Analysis of baseline activity
Analyze CRs in a different way
    Distribution of vigour, bout duration, interbout interval, BOUT FREQUENCY, BOUT AMPLITUDE
    Interbout interval: Use autocorrelation to see typical delays between the beginning of bouts.
    Normalized vigor
    For different parameters:
    Velocity
    Bout duration
    Interbout duration
    Plot normalized vigor in log scale
    Structure of bouts: 2D histogram with tail tracking

discard animals that don’t show a rate of movement high enough?
Effect size beside p-value
Variability fish to fish or trial to trial?

Long-term
Overlay session 1 and 2
Long-term: Discard fish that have not extinguished fully by the last pre block in the second session

Imaging
Estimate background with mask
Identify the planes over the exp.
Identify plane changes larger than 7 um or restrict the analysis to some periods of the experiment
Do they match the protocol?
Check: no unexpected UV
Confirm discarded fish Delay

Extra
    Power analysis
    p-value with 15 fish.
    Then, with 14 of the fish how many of the shuffles are significantly different from the 15 fish…
    When is the number of shuffles  below 75 %.
????????????????????
```

## Attachment 1 — Analysis and experiment checklist

```text
Power analysis
p-value with 15 fish.
Then, with 14 of the fish how many of the shuffles are significantly different from the 15 fish…
When is the number of shuffles  below 75 %.

For the paper:
Highlight in all plots with single fish the example fish shown at the beginning. Say their ages.
Say what the gray bars indicate in the plots (division of exp. phases)
Indicate p-values in the captions

What’s missing
Scheme of setups
Provide code: Arduino, Protocol Makers, Analysis
 
Provide:
	Histograms showing that the multiple controls provided really randomly unpaired CS and US
	Schemes of the setups
Relative positions of all LEDs
Angle and distance of the UV LED
Show schemes of all protocols
Black tube used to calibrate UV
Arduino codes
Analysis code
Protocol makers


Heatmaps pooled data
	
	Heatmap with fraction of fish swimming in each time bin
	
	Try other ways to do the heatmaps

LME vs Alfonso's method
Average control pooled data aligned to US
Also show heatmap of US aligned data for all (weak and strong) US. And raw vigor
How do they analyze data in Meghan's paper
How are spikes usually analyzed
Filipe's suggestion's about Gallistel papers (calculate informativeness per trial)
	Check Gallistel's new work

100 trials experiment. Then, c-fos

Label ca8 with anti-caspase AB (cell death marker)

Immobility by the amygdala



Review all the code
Describe by words all the code

Define how to discard fish

Differences between delay and trace



Preprocessing
Analyze single fish protocols
	Check number of fish in protocol plots vs pkl
Plot single fish data
	Check number of fish in data plots vs pkl
	Look for misaligned data
	Look for mislabeled data
Check the Excel spreadsheets with the report of the exp.
Discard fish
	Write down how this was done
Join all fish per condition
Analyze protocols of pooled data

If split experiment
	Merge datasets
	Plot pooled data

Plots
	CONFIRM THE NUMBER OF FISH USED IN EACH PLOT





Which datasets to merge with first 3-s fixed trace?

Pool all similar trace fish (for high resolution plot)




Baseline activity
Plot of baseline

Interbout interval
Use autocorrelation to see typical delays between the beginning of bouts.

Raw data. Structure of bouts
Reconstruct X, Y to see bouts with too large angles. Normal that the maximum tail angle is over 260 deg? 
Analyze the dynamics of the tail movements (I might be missing sth in the structure of the movements)
Understand tail tracking. COMPARE TAIL ANGLE AND TAIL ANGLE VELOCITY WITH VIGOR
Plot with cloud of points
Animation showing from Tom to show tail movements


Vigor
Different ways of calculating vigor
Does my vigour correlate with movement?
Ruben uses std deviation over 70 ms to calculate vigor
Understand vigor
Distribution of vigour, bout duration, interbout interval, BOUT FREQUENCY, BOUT AMPLITUDE

Normalized vigor
For different parameters:
	Velocity
	Bout duration
	Interbout duration
Plot normalized vigor in log scale

Plots with SEM
Understand SEM
Scatter plot with mean and SEM per session. Use the median
How many degrees of freedom when calculating SEM?
SEM in boxplot
Scatter plot with mean and SEM

CR window
Make those plots I used to make. Timepoint by timepoint. Helps to choose the cr_window
CS offset may be a stimulus itself
Cr_window might be the trace interval
What should be the CR dur.?
Change cr_window to cs_duration?
Change baseline_window to cr_window?

Catch trials
Do fish learn the expected time at which the US starts? Do fish “assume” that once the expected time of the US onset passes and the US is omitted no US will be shown in that trial? For how long does the fish expect the US?

Expectation of US
Do fish learn the expected time at which the US starts? Do fish “assume” that once the expected time of the US onset passes and the US is omitted no US will be shown in that trial? For how long does the fish expect the US?
Plot pre, catch and post trials only

Align data to US
Do not calculate Normalized Vigor for US-aligned data
	Plot control CS- and US-aligned data overlayed with delay and trace

Analysis of controls
Analyze shuffled data
Calculate contingency, after reading "Temporal maps and informativeness in associative learning"

Discarding
How to exclude from some analyses trials in controls (in data aligned to CS) that have an US in pre-CS?
How to discard fish
Exclude some trials in controls
Check identities of individual fish
Discard dead fish
Compare quality of single fish with its picture
discard animals that don’t show a rate of movement high enough?
Discard trials with US in pre-CS
Long-term: Discard fish that have not extinguished fully by the last pre block in the second session

Learners vs non-learners
Calculate success rate
How to classify learners?
More learners in the morning?
How learners look like? Check print screens

Ideas for the analysis
Estimate noise in measuring vigor, using no-bout periods. Then, discount that from trial data.
Discard period after US?
Spike triggered average
Correlation
Read about superlets and try to use it?
Analysis with superlets

Stats
Still need ranksum
In long-term exp., do Kruskal-Wallis in parts
Effect size beside p-value
General mixed-model effect
Mixed effects model
Try to analyze data as in Hippocampal Network Reorganization Underlies the Formation of a Temporal Association Memory
Apply statistical method suggested by Mike on 20220316
Repeat measures test!!!

Extinction

Variability fish to fish or trial to trial?




Long-term
Overlay session 1 and 2



Imaging
Estimate background with mask
Identify the planes over the exp.
Identify plane changes larger than 7 um or restrict the analysis to some periods of the experiment
Do they match the protocol?
Check: no unexpected UV

	1. Responses to US in different conditions (duration of UV and concentration of optovin)
		a. Quantify
		b. Measure reliability (Std, variance…)
	
	2. First CC exp. (moving 4-s CS; delay, delayNoOpt, Fixed 2.5-s trace)
		Only show late pre-train
		
	
	
	3. Study to develop the activation part (4 conditions: with or without optovin, with or without UV)
		
	4. Final CC exp. for delay (static 10-s CS; delay, increasing trace)
		Increasing trace in the appendix
		
	5. Final CC exp. for fixed 3-s trace (3-s trace, increasing trace)
		Increasing trace in the appendix
		
	6. 3-s vs 10-s trace (appendix)
		Maybe move to main text
		3-s trace using 10-13 s window

	7. Delay MK-801 (no, low, high MK)
		
	8. Trace MK-801 (no, high MK)
		Discard fish. Check protocols
		
	9. Delay massed vs spaced training long-term memory
	10. Trace massed vs spaced training long-term memory

	11. Trace partially reinforced with no US when not paired (different number of US in fully vs partially reinforced)
	12. Trace partially reinforced with US 30 s after CS when not paired (same number of US in fully vs partially reinforced)

```

## Attachment 2 — Alternate checklist with figure typography

```text
Power analysis
p-value with 15 fish.
Then, with 14 of the fish how many of the shuffles are significantly different from the 15 fish…
When is the number of shuffles  below 75 %.

100 trials experiment. Then, c-fos



Label ca8 with anti-caspase AB (cell death marker)

Immobility by the amygdala


Heatmap with fraction of fish swimming in each time bin
Try other ways to do the heatmaps

For the paper:
Highlight in all plots with single fish the example fish shown at the beginning. Say their ages.
Say what the gray bars indicate in the plots (division of exp. phases)
Indicate p-values in the captions

What’s missing
Scheme of setups
Provide code: Arduino, Protocol Makers, Analysis
 
Provide:
	Histograms showing that the multiple controls provided really randomly unpaired CS and US
	Schemes of the setups
Relative positions of all LEDs
Angle and distance of the UV LED
Show schemes of all protocols
Black tube used to calibrate UV
Arduino codes
Analysis code
Protocol makers


LME vs Alfonso's method
Average control pooled data aligned to US
Also show heatmap of US aligned data for all (weak and strong) US. And raw vigor
How do they analyze data in Meghan's paper
How are spikes usually analyzed
Filipe's suggestion's about Gallistel papers (calculate informativeness per trial)
	Check Gallistel's new work


Font of images to Arial
Fontsize
Sizes of all traces
Positions of everything in the images



Review all the code
Describe by words all the code

Define how to discard fish

Differences between delay and trace



Preprocessing
Analyze single fish protocols
	Check number of fish in protocol plots vs pkl
Plot single fish data
	Check number of fish in data plots vs pkl
	Look for misaligned data
	Look for mislabeled data
Check the Excel spreadsheets with the report of the exp.
Discard fish
	Write down how this was done
Join all fish per condition
Analyze protocols of pooled data

If split experiment
	Merge datasets
	Plot pooled data

Plots
	CONFIRM THE NUMBER OF FISH USED IN EACH PLOT





Which datasets to merge with first 3-s fixed trace?

Pool all similar trace fish (for high resolution plot)




Baseline activity
Plot of baseline

Interbout interval
Use autocorrelation to see typical delays between the beginning of bouts.

Raw data. Structure of bouts
Reconstruct X, Y to see bouts with too large angles. Normal that the maximum tail angle is over 260 deg? 
Analyze the dynamics of the tail movements (I might be missing sth in the structure of the movements)
Understand tail tracking. COMPARE TAIL ANGLE AND TAIL ANGLE VELOCITY WITH VIGOR
Plot with cloud of points
Animation showing from Tom to show tail movements


Vigor
Different ways of calculating vigor
Does my vigour correlate with movement?
Ruben uses std deviation over 70 ms to calculate vigor
Understand vigor
Distribution of vigour, bout duration, interbout interval, BOUT FREQUENCY, BOUT AMPLITUDE

Normalized vigor
For different parameters:
	Velocity
	Bout duration
	Interbout duration
Plot normalized vigor in log scale

Plots with SEM
Understand SEM
Scatter plot with mean and SEM per session. Use the median
How many degrees of freedom when calculating SEM?
SEM in boxplot
Scatter plot with mean and SEM

CR window
Make those plots I used to make. Timepoint by timepoint. Helps to choose the cr_window
CS offset may be a stimulus itself
Cr_window might be the trace interval
What should be the CR dur.?
Change cr_window to cs_duration?
Change baseline_window to cr_window?

Catch trials
Do fish learn the expected time at which the US starts? Do fish “assume” that once the expected time of the US onset passes and the US is omitted no US will be shown in that trial? For how long does the fish expect the US?

Expectation of US
Do fish learn the expected time at which the US starts? Do fish “assume” that once the expected time of the US onset passes and the US is omitted no US will be shown in that trial? For how long does the fish expect the US?
Plot pre, catch and post trials only

Align data to US
Do not calculate Normalized Vigor for US-aligned data
	Plot control CS- and US-aligned data overlayed with delay and trace

Analysis of controls
Analyze shuffled data
Calculate contingency, after reading "Temporal maps and informativeness in associative learning"

Discarding
How to exclude from some analyses trials in controls (in data aligned to CS) that have an US in pre-CS?
How to discard fish
Exclude some trials in controls
Check identities of individual fish
Discard dead fish
Compare quality of single fish with its picture
discard animals that don’t show a rate of movement high enough?
Discard trials with US in pre-CS
Long-term: Discard fish that have not extinguished fully by the last pre block in the second session

Learners vs non-learners
Calculate success rate
How to classify learners?
More learners in the morning?
How learners look like? Check print screens

Ideas for the analysis
Estimate noise in measuring vigor, using no-bout periods. Then, discount that from trial data.
Discard period after US?
Spike triggered average
Correlation
Read about superlets and try to use it?
Analysis with superlets

Stats
Still need ranksum
In long-term exp., do Kruskal-Wallis in parts
Effect size beside p-value
General mixed-model effect
Mixed effects model
Try to analyze data as in Hippocampal Network Reorganization Underlies the Formation of a Temporal Association Memory
Apply statistical method suggested by Mike on 20220316
Repeat measures test!!!

Extinction

Variability fish to fish or trial to trial?




Long-term
Overlay session 1 and 2



Imaging
Estimate background with mask
Identify the planes over the exp.
Identify plane changes larger than 7 um or restrict the analysis to some periods of the experiment
Do they match the protocol?
Check: no unexpected UV

1. Responses to US in different conditions (duration of UV and concentration of optovin)
	a. Quantify
	b. Measure reliability (Std, variance…)

2. First CC exp. (moving 4-s CS; delay, delayNoOpt, Fixed 2.5-s trace)
	Only show late pre-train
	


3. Study to develop the activation part (4 conditions: with or without optovin, with or without UV)
	
4. Final CC exp. for delay (static 10-s CS; delay, increasing trace)
	Increasing trace in the appendix
	
5. Final CC exp. for fixed 3-s trace (3-s trace, increasing trace)
	Increasing trace in the appendix
	
6. 3-s vs 10-s trace (appendix)
	Maybe move to main text
	3-s trace using 10-13 s window

7. Delay MK-801 (no, low, high MK)
	
8. Trace MK-801 (no, high MK)
	Discard fish. Check protocols
	
9. Delay massed vs spaced training long-term memory
10. Trace massed vs spaced training long-term memory

11. Trace partially reinforced with no US when not paired (different number of US in fully vs partially reinforced)
12. Trace partially reinforced with US 30 s after CS when not paired (same number of US in fully vs partially reinforced)

```

## Attachment 3 — Controls, imaging and future experiments

```text
All possible controls
	No CS
	No US
	Without optovin
	vs Delay
	

Try ablation manual of the pallium after learning from Thomas Michael Ryan
	If it works, compare delay to trace in ablated fish, as in the goldfish paper
		


Controls for the optovin stimulus
	○ Is the optovin stimulus really aversive?
Aversiveness seems to be a concept very well defined. An animal avoids or escapes from an aversive stimulus.
Wee et al. - 2019 - Zebrafish oxytocin neurons drive nocifensive behavior via brainstem premotor targets.pdf
	How to check this?
Add tracking of position and closed-loop to my setup. Add a landmark to the arena.
If the animal is on the “wrong” side, shine the light.
		§ Not this way:
Freely swimming: fish only gets the optovin stimulus on some part of the arena
Use a cold mirror to illuminate half of the arena.
Head restrained: tail flick “moving the animal” to the opposite side of the stimulus.
But this may not be enough.
Spinalized preparations also “beat the tail".
	○ Can UV light be itself the US?
Same learning experiment (e.g., delay conditioning) in head-embedded condition without optovin (but still with DMSO?).
Do not do these:
	○ Is it freezing (after the optovin stimulus and as the conditioned response)?
Difficult to know.
What is the definition of freezing?
Would require looking into the heartbeat, for example.
	○ Is the UV light working as a CS?
I do not think so. We see the conditioned response right after the CS onset.
Gokul’s idea: same delay assay and then post-conditioning in water without optovin.
I do not love this: it requires manipulating the animal during the experiment to remove the water with optovin.
	○ Learning in freely swimming using optovin.
For Gokul?




Freely swimming exp.
USE TOM’S CODE
	• [ ] Open loop, stimulus every 10 s
	• [ ] The control is the same thing without optovin
	• [ ] Add condensers to the electronic system
	• [ ] Prepare software to test aversiveness of the optovin stimulus in freely-swimming

	The optovin stimulus is an aversive stimulus for zebrafish larvae (stronger than UV light on its own) and, therefore, UV light cannot be used as the US on its own
		
		How to test the aversiveness to the optovin stimulus?
			1. Choice test (2 chambers)
			2. Choice test (gradient of either UV light or optovin itself)
			3. Place conditioning (closed loop, projector)
			
		
		Nothing;	Freely swimming	Testing the aversion to optovin might be more important than long-term memory.
		Optovin+UV;	2 chambers, one with 100-ms pulses of UV, the other without the UV light. Optovin in the water.	
		No optovin + UV;		TEST WITH APV OR OTHER DRUGS?
		Optovin + no UV.
	
	Imaging during delay and trace conditioning
		Delaynoopt might be important when imaging.	Delay: Slightly different from Delay in the previous experiment. For every trial, CS duration should match the interval between CS onset and US onset + 1 s.	?Increasing trace (Take it to an extreme an see when it is no longer enough to maintain the learned response)
			        	
		Delay condition here requires adapting Arduino and C# code	        	No need to image the stimulation part in the SCAPE?
				
				Whole-brain imaging (elavl3) or just focus on the pallium
				        ?activity in the cerebellum and forebrain
				        ?Activity in the pallium?
				                Maybe hippocampal/pallial-dependent or -independent
				        Differences between delay and trace
				        Any particular indication of trace signal?
				?Get a line labelling the pallium
				Neurotransmitter specific line
				
				Whole-brain imaging will also show activity at least in the cerebellum, but this has already been more studied.
				Just forebrain simplifies a lot the analysis and is enough to directly test my hypothesis.
				        (Activity in the forebrain during learning;
				        Different activity patterns during delay and trace conditioning;
				        Trace interval-specific activity in the pallium.)
				        
				        
				        
		

Image the cerebellum and compare CS neurons in delay and hippocampus

What is the effect of Puromycin on savings?

After the long-term gap, is the memory stored in a different place of the brain?

Zebrafish larvae show NMDAR-dependent learning
	NMDAR blockers (antogonists, AGONISTS AND SO ON) or protein inhibitors
	APV
	CPP
	MAPK inhibitors
	AMPAR??
	
	By leveraging region and cell-type specificity of a genetically based approach, this study established that an NMDA-related process specifically in CA1 pyramidal cells may be critical for temporal associative learning. (Kitamura, Macdonald and Tonegawa, 2015)
	Learning during TFC was largely blocked by exposure of the fish to 2-amino-5-phosphonovaleric acid (APV) (Fig. 1H; P < 0.01, Mann–Whitney U test), suggesting a dependence of TFC learning on NMDA receptor–based synaptic plasticity. (Dempsey et al., 2022)
	
Long-lasting memory
	Potentially not ideal ?Anisomycin to inhibit protein synthesis (also cycloheximide)
May react with optovin or UV
	


Extra
	
	Is extinction already happening in the last part of the increasing trace? Experiment suggested by Mike to check whether fish cannot make the long-trace. Stop sliding US onset in trace and go to post-cond. Test potential fading away.
	
	?Manual ablation of the pallium?
	?AVP drug to block NMDAR followed by mglusniffer [glutamate indicator]
	Ablation of those neurons associated with the trace signal (“mental representation of CS”)
	?can still do delay but not trace
	Stain the hippocampus to assess the ablated neurons and which might have regenerated or so
	
	gama321 line has GABA neurons in SPa labelled
	gad1b line
	Dopamine sensor
	Huc restricting imaging to the forebrain?
	Test the effects of oxytocin agonists and antagonists
	Ablation with MTZ/nitroreductase
	Test AMPA
		AMPA drug to boost learning
		CC dependence on AMPA receptors
			Some drugs that have been used to test the importance of AMPA receptors in classical conditioning are:
			○ CNQX (6-cyano-7-nitroquinoxaline-2,3-dione), which is a competitive antagonist that blocks AMPA receptors and prevents synaptic transmission12. CNQX can impair classical conditioning or memory retrieval when applied before or after training12.
			○ Aniracetam, which is a positive allosteric modulator that enhances AMPA receptor function and synaptic plasticity23. Aniracetam can facilitate classical conditioning or memory retrieval when applied before or after training23.
			○ KN-93, which is a CaMKII inhibitor that reduces AMPA receptor levels and stability1. KN-93 can impair classical conditioning or memory retention when applied after training1.
			
			1. nature.com2. frontiersin.org3. frontiersin.org
			
			From <https://www.bing.com/search?pglt=673&q=what+is+effect+size&cvid=51c7536c12144347a4d552743861e3b5&aqs=edge.0.0l9.4480j0j1&FORM=ANAB01&PC=U531&showconv=1> 
		
	pERK
	Oxytocin blocker
	
	 
	If there is a setup working for optogenetics by then, might be able to perturb the activity in the trace neurons during the trace interval, in trace conditioning.
	
	Ablation of a subset of the trace neurons in the pallium. Then, behavioral experiments. (I know this is vague.)
	(Later check the ablated neurons in the confocal.)
	
	João
		focus on trace because it’s more interesting
		ablation of neurons responsible for “mental representation of CS”
		can still do delay cond. but not trace
		also, find neurons responsible for freezing but not learning
		use “freezing” behavior after the optovin pulse
		no one has look into whole-brain neural activity during classical conditioning
		find neurons responsible for freezing but not learning?
		use “freezing” behavior after the optovin pulse
		
		Any drug that specifically affects the hippocampus or prevents trace conditioning.

		Sliding trace
			Take it to an extreme an see when it is no longer enough to maintain the learned response
	a. Maximum trace interval
		i. First, sliding trace until 5-s (or longer gap)
		ii. Pick a few intervals and compare them in a fixed version of trace? (may not make sense)
		Take it to an extreme an see when it is no longer enough to maintain the learned response
		
	b. Savings
		Extinction and then relearning with less trials
	c. Discriminative conditioning
		CS- vs CS+
	d. Renewal
		Train in white, retrain in red and vice-versa. Extinction, then change the context and repeat the conditioning. [Renewal is hippocampus dependent]
	e. Generalization
		Train in white, test in red and vice-versa. Post-conditioning done with another CS color. Is the color enough to elicit the CR?
	f. Generalization combined with discriminative conditioning?
	g. Extend the CS sometimes to see how the animals react
	h. Vary the time at which the US is presented during the CS (a control: random timing of US in each trial)
	
	
	
	Measure the heart rate
	Track the eyes
	
	Measure delays of each setup, for each protocol
	
	Add plot (C#) to see the health of the fish online
	Calibrate the UV duration for each fish
	Analyze cortisol levels
	Target just the tail with mirrors, lenses, optic fiber or a laser.
	Use dendra from Ruth
	INSTEAD OF USING TAC1, USE GAD1B TO LOOK AT THE WHOLE STRIATUM
	
	
	Immunos after learning experiment and co-register
	


Calibrate the UV LEDs in the SCAPE

Measure light intensity of CS LEDs
Correct Edite's scheme of the SCAPE




```
