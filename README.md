\# D-MOP



\## Diffusion-based Malware Opcode Purification



D-MOP is a research project focused on \*\*malware opcode analysis and purification of perturbated malware using Variational Autoencoders (VAEs) and diffusion models under adaptive attacks\*\*.



The project investigates the robustness of opcode-based malware classification systems and explores generative models for recovering useful malware representations after perturbation.



\---



\## Overview



Machine-learning-based malware classifiers can be affected by adversarial and semantics-preserving perturbations.



D-MOP investigates a purification pipeline that attempts to recover meaningful opcode representations from perturbed malware samples before they are passed to a malware classifier.



The project focuses on:



\- Malware opcode analysis

\- Opcode-based malware classification

\- Opcode perturbation

\- Adaptive attack evaluation

\- VAE-based representation learning

\- Diffusion-based purification

\- Purification of perturbed malware representations

\- Robust malware detection



\---



\## D-MOP Pipeline



```text

&#x20;                        Malware Samples

&#x20;                              |

&#x20;                              v

&#x20;                       Opcode Extraction

&#x20;                              |

&#x20;                              v

&#x20;                     Opcode Representation

&#x20;                              |

&#x20;                   +----------+----------+

&#x20;                   |                     |

&#x20;                   |                     |

&#x20;                   v                     v

&#x20;            Baseline Path         Perturbation / Attack

&#x20;                   |                     |

&#x20;                   |                     v

&#x20;                   |              Perturbed Opcode

&#x20;                   |              Representation

&#x20;                   |                     |

&#x20;                   |                     v

&#x20;                   |             VAE / Diffusion

&#x20;                   |                Purifier

&#x20;                   |                     |

&#x20;                   |                     v

&#x20;                   |              Purified Opcode

&#x20;                   |              Representation

&#x20;                   |                     |

&#x20;                   +----------+----------+

&#x20;                              |

&#x20;                              v

&#x20;                     Malware Classifier

&#x20;                              |

&#x20;                              v

&#x20;                          Evaluation

