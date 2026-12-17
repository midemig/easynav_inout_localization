# Estado del arte para el árbitro de localizadores (2026-12-17)

Búsqueda hecha por un subagente con acceso web. **Verificado solo a nivel de ficha bibliográfica o resumen**, no de
texto completo; lo marcado «(sin verificar)» no se pudo confirmar. Repasar antes de citar.

## A. Trabajo previo más cercano

| Referencia | Qué hace | Diferencia con el árbitro |
|---|---|---|
| Urcola, Lorente, Villarroel, Montano, «Seamless Indoor-Outdoor Robust Localization for Robots», ROBOT2013, Springer AISC 253. DOI 10.1007/978-3-319-03653-3_21 | transición sin costuras entre zona con mapa láser y zona GPS | sensores concretos, no fuentes caja negra con calidad |
| Cao, Usai, Gu, Rizzo (2025), «Localization Handover for Mobile Robots: A Seamless Indoor-Outdoor Approach», JINT 111(3). DOI 10.1007/s10846-025-02282-9 | relevo UWB / GPS con Kalman en la zona de transición | sin LiDAR con mapa ni arbitraje por evidencia |
| Moore y Stouch (2014), «A Generalized EKF Implementation for ROS» (robot_localization), IAS-13. DOI 10.1007/978-3-319-08338-4_25 | EKF genérico, esquema dual odom/map | se fía de la covarianza informada, umbral de Mahalanobis fijo; sin calidad, re-anclaje ni resiembra |
| Carlson (1990), «Federated square root filter for decentralized parallel processors», IEEE TAES 26(3). DOI 10.1109/7.106130 | filtros locales + maestro con reparto de información y reset | exige acceso a los filtros locales |
| Autoware `pose_estimator_arbiter` | conmuta NDT / YabLoc / Eagleye / ArTag por zona o densidad de mapa | conmutación dura y geográfica |
| Autoware `pose_instability_detector` | compara la pose del EKF con la estima integrando el twist | solo diagnóstico; lo más parecido a la regla 2 |
| Santamaria-Navarro et al. (2019), «Towards Resilient Autonomous Navigation of Drones» (HeRO), ISRR. arXiv:2008.09679 | varias odometrías caja negra, tests de confianza, multiplexor, re-inicialización de las que fallan | selecciona en vez de fusionar; sin fuentes globales con offset. Cercano a la regla 3 |
| Merfels y Stachniss (2016), «Pose fusion with chain pose graphs for automated driving», IROS | fusión genérica de fuentes de pose global y odometría en grafo deslizante | sin calidad ni resets; competidor conceptual directo |
| Al Hage, El Najjar, Pomorski (2017), «Multi-sensor fusion approach with fault detection and exclusion based on the Kullback-Leibler divergence», Information Fusion 37 | filtro de información con residuo KL para FDE | excluye (binario), no infla ni re-ancla |
| Akai, Morales, Murase (2018), «Simultaneous pose and reliability estimation using CNN and Rao-Blackwellized particle filter», Advanced Robotics 32(17) | fiabilidad del localizador como variable latente | dentro de un único localizador, con aprendizaje |

También: Yin et al., Ground-Fusion (arXiv:2402.14308), comprobación de consistencia del GNSS con las ruedas.

## B. Técnicas con principios

1. **Correlación desconocida.** Covariance Intersection (Julier y Uhlmann, ACC 1997); Split CI (Li, Nashashibi, Yang,
   IEEE T-ITS 2013, DOI 10.1109/TITS.2013.2267800); Inverse CI (Noack et al., Automatica 2017, DOI sin verificar);
   Ellipsoidal Intersection (Sijs, Lazar, van den Bosch, ACC 2010).
2. **Fuentes inconsistentes.** Covariance Union (Uhlmann, Information Fusion 4(3), 2003, DOI
   10.1016/S1566-2535(03)00036-8).
3. **Adaptativo / robusto.** IAE (Mehra 1972; Mohamed y Schwarz, J. Geodesy 1999); VB-AKF (Särkkä y Nummenmaa, IEEE
   TAC 2009); Student-t (Agamennoni, Nieto, Nebot, IEEE TSP 2012); Huber (Karlgaard y Schaub 2007); Chang (J. Geodesy
   2014); DCS (Agarwal et al., ICRA 2013); switchable constraints (Sünderhauf y Protzel, IROS 2012); GNC (Yang et al.,
   RA-L 2020).
4. **Validez como probabilidad.** PDAF (Bar-Shalom y Tse, Automatica 1975); IMM (Blom y Bar-Shalom, IEEE TAC 1988);
   indicador Beta-Bernoulli (Wang et al., IEEE SPL 2018).
5. **Ruido coloreado.** Diferenciación de medidas (Bryson y Henrikson 1968; Petovello et al., J. Geodesy 2009);
   Schmidt-Kalman (Schmidt 1966, sin verificar).
6. **Consistencia sin ground truth.** Three-cornered hat (Gray y Allan 1974); con correlaciones (Premoli y Tavella,
   IEEE TIM 1993); NIS (Chen et al., «Weak in the NEES?», FUSION 2018, arXiv:1807.08855).

## C. Opinión del subagente (novedad por complejidad)

1. Three-cornered hat sobre incrementos como formalización de la regla 2 (no encontró usos en arbitraje de
   localizadores).
2. Calidad como prior Bernoulli de validez, con R adaptativa.
3. Split CI para la odometría compartida, más ruido Gauss-Markov.
4. Covariance Union como estado «en disputa» de la regla 3.

No encontró ningún trabajo que combine las tres reglas en un filtro; la búsqueda no fue exhaustiva.
