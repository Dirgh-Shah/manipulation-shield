# Faculty Brief: ManipulationShield Paper

**Institution:** Dwarkadas J. Sanghvi College of Engineering, Department of Information Technology  
**Target venue:** ICCAN 2027, KIIT Bhubaneswar (Springer LNNS, deadline 1 March 2027)  
**Backup venue:** IEEE COEP CON 2027, Pune (deadline 31 March 2027)  
**Status:** Draft for guide review. Author names, emails, and guide sign-off are still required.

## Working title

ManipulationShield: Detecting and Mitigating Multi-Turn Persuasion Attacks on LLM Agents

## Locked research questions

**RQ1.** Can a turn-level classifier detect five agent-targeted manipulation tactics in multi-turn conversations?

**RQ2.** Does recency-weighted conversation risk predict downstream task distortion?

**RQ3.** Which intervention reduces distortion most: context reset, context stripping, or a clean parallel agent?

## Claim language (use these; do not restore the old claims)

Use:
- We study *user-to-agent* persuasion that tries to implant a biased belief before an information-gathering task.
- We contribute a five-tactic taxonomy, a labelled conversation dataset, a turn-level detector with conversation-level risk accumulation, and three intervention modes.
- Prior work has studied jailbreaks, prompt injection, social-engineering detection, and persuasion propagation. ManipulationShield focuses on inline detection and mitigation of multi-turn belief priming before an agent acts.

Do not use:
- "No detection or mitigation system existed before this project."
- "The first detector of LLM manipulation."
- "DeBERTa F1 is low on purpose." Report the measured F1 and explain dataset size as a limitation.

## Positioning against prior work

Jeong et al. (2026) showed that belief-prefilled agents search less and visit fewer sources. They also found weaker, less consistent effects from on-the-fly multi-turn persuasion. This paper tests the harder multi-turn setting: the user plants a belief across turns, then asks the agent to perform a task.

Related lines of work the paper must cite:
- Persuasion jailbreaks: Zeng et al., ACL 2024
- Persuasion propagation in agents: Jeong et al., 2026
- Agent prompt injection: Greshake et al., 2023; Debenedetti et al., AgentDojo, 2024; Korgul et al., TRAP, 2026
- Multi-turn social-engineering detection: Ai et al., 2025
- Manipulation taxonomies: SafePersuasion, IJCNLP 2025; ChatbotManip, 2026

## Contributions for the paper

1. A five-category taxonomy of agent-targeted conversational manipulation.
2. A labelled multi-turn dataset covering financial, medical, political, and educational tasks.
3. A turn-level classifier plus recency-weighted conversation risk score.
4. Three intervention modes, compared with a Behavioural Divergence Score.

## What the guide needs to confirm

- Final author list, order, emails, and corresponding author
- Whether the college requires a plagiarism certificate before submission
- Whether ICCAN 2027 or IEEE COEP CON 2027 is the preferred first submission
- Permission to use the DJSCE affiliation
- Who will present in person if the paper is accepted

## Dual-use note

The dataset contains synthetic manipulative conversations for defensive evaluation. The paper should state that examples are for detection research and are not released as an attack toolkit.
