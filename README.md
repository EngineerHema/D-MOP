# D-MOP



## Diffusion-based Malware Opcode Purification



D-MOP is a research project focused on **malware opcode analysis and purification of perturbated malware using Variational Autoencoders (VAEs) and diffusion models under query-guided and search-based attacks**.



The project investigates the robustness of opcode-based malware classification systems and explores generative models for recovering useful malware representations after perturbation.



---



## Overview



Machine-learning-based malware classifiers can be affected by adversarial and semantics-preserving perturbations.



D-MOP investigates a purification pipeline that attempts to recover meaningful opcode representations from perturbed malware samples before they are passed to a malware classifier.



The project focuses on:



- Malware opcode analysis

- Opcode-based malware classification

- Opcode perturbation

- Evaluation under query-guided and search-based attacks (the attacker does not adapt to the defense)

- VAE-based representation learning

- Diffusion-based purification

- Purification of perturbed malware representations

- Robust malware detection



---



## D-MOP Pipeline



```text

                        Malware Samples

                              |

                              v

                       Opcode Extraction

                              |

                              v

                     Opcode Representation

                              |

                   +----------+----------+

                   |                     |

                   |                     |

                   v                     v

            Baseline Path         Perturbation / Attack

                   |                     |

                   |                     v

                   |              Perturbed Opcode

                   |              Representation

                   |                     |

                   |                     v

                   |             VAE / Diffusion

                   |                Purifier

                   |                     |

                   |                     v

                   |              Purified Opcode

                   |              Representation

                   |                     |

                   +----------+----------+

                              |

                              v

                     Malware Classifier

                              |

                              v

                          Evaluation

