# What others do (RL locomotion) — and what it means for Takeuma Tag (2026-12-08)

1. Action = scaled offset from a well-chosen DEFAULT POSE, sent to PD joint servos; actions clipped to [-1, 1]
   (MuJoCo Playground; Walk in the Park: "constraining the action space is crucial" and "the default angles
   significantly affect exploration"; Peng & van de Panne 2017: position targets beat torques).
   → Our plateau was exactly a bad default pose (scripted lift reference); v8 re-centres it. For walking: policy
     outputs PD-target offsets around a good nominal stilt pose, small action scale.
2. Pose-deviation reward exp(-|q - q_default|^2) keeps actions centred (Playground). → add a mild term in v8+.
3. DeepMimic: Reference State Initialisation (start episodes at random points of the reference motion, e.g. mid-hold)
   and Early Termination on falls are "critical" for hard skills. → mid-hold resets (deferred in v4) should come back.
4. Massively parallel GPU simulation (MJX / MuJoCo Playground, Isaac): thousands of envs, minutes per policy.
   → We run 12 CPU envs at ~1.9k steps/s. MJX on the RTX 4060 could be 10–100× faster, but grip.py's
     mjcb_passive callback (grip twist/tilt springs) isn't supported in MJX — would need re-expressing as joints/tendons.
5. Hybrid "known controller + RL" was applied to a stilt-type biped as far back as 1997 (NeurIPS) — our residual-on-LQR
   is a recognised approach; for full walking the field mostly uses pure PD-offset policies (+ teacher–student,
   domain randomisation, asymmetric critic — already planned for sand/mud).
6. Robots walking on human-style stilts with RL: essentially no prior work found — this project is novel territory.

Sources: MuJoCo Playground (researchgate 388963787); arXiv 2603.02443; arXiv 2406.01152 (survey); arXiv 2208.07860
(Walk in the Park); arXiv 2509.10128; arXiv 2607.24036 (WARL); arXiv 1804.02717 (DeepMimic); NeurIPS 1997
"Hybrid reinforcement learning and its application to biped robot control".
