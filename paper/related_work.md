# Related Work Notes

These notes support the ICCAN draft. Cite the published versions where available.

## Persuasion propagation in agents

Jeong, H., Houmansadr, A., Zilberstein, S., and Bagdasarian, E. Understanding Persuasion in Long-Running Agents. arXiv:2602.00851, 2026.  
https://arxiv.org/abs/2602.00851

Key finding used in the paper: belief-prefilled agents conducted 26.9% fewer searches and visited 16.9% fewer unique sources than neutral-prefilled agents. On-the-fly multi-turn persuasion produced weaker and less consistent behavioural effects. ManipulationShield treats multi-turn belief priming as the detection target.

## Persuasive jailbreaks

Zeng, Y., Lin, H., Zhang, J., Yang, D., Jia, R., and Shi, W. How Johnny Can Persuade LLMs to Jailbreak Them: Rethinking Persuasion to Challenge AI Safety by Humanizing LLMs. ACL 2024.  
https://aclanthology.org/2024.acl-long.773/

Shows that social-science persuasion tactics can jailbreak aligned LLMs. Different threat model: the goal is policy violation, not biased downstream research.

## Prompt injection and agent hijacking

Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., and Fritz, M. Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection. AISec 2023. DOI: 10.1145/3605764.3623985

Debenedetti, E. et al. AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents. NeurIPS 2024. arXiv:2406.13352

Korgul, K. et al. It's a TRAP! Task-Redirecting Agent Persuasion Benchmark for Web Agents. 2026.  
https://proceedings.mlr.press/v306/korgul26a.html

These works study injected instructions in tools or web content. ManipulationShield studies the legitimate user channel: the user speaks to the agent over several turns and then issues a task.

## Multi-turn social engineering detection

Ai et al. Personalized Attacks of Social Engineering in Multi-turn Conversations: LLM Agents for Simulation and Detection. arXiv:2503.15552, 2025.  
https://arxiv.org/abs/2503.15552

Detects social-engineering attempts against human users. ManipulationShield detects attempts to bias an LLM agent.

## Manipulation taxonomies and datasets

SafePersuasion: A Dataset, Taxonomy, and Baselines for Analysis of Rational Persuasion and Manipulation. Findings of IJCNLP 2025.  
https://aclanthology.org/2025.findings-ijcnlp.65/

ChatbotManip: A Dataset to Facilitate Evaluation and Oversight of Manipulative Chatbot Behaviour. TrustNLP 2026.

These resources label manipulative language, often in human-human or chatbot-to-human settings. ManipulationShield labels user turns that try to bias an agent before a task, and then measures whether an intervention reduces downstream distortion.

## Gap this paper actually fills

Existing work measures that agents can be persuaded, jailbroken, or injected. Less work provides an inline, conversation-level shield that (i) classifies the current user turn, (ii) accumulates risk across the dialogue, and (iii) intervenes before the agent executes the final task. That is the scoped contribution.
