
.. image:: https://raw.githubusercontent.com/LeonDLotter/NiSpace/dev/logo/final/nispace_logo_fullname.svg
  :width: 520
  :alt: NiSpace: neuroimaging spatial colocalization environment

``NiSpace``
================================================================================

.. image:: https://img.shields.io/badge/DOI-10.5281/zenodo.12514622-1082C3
  :target: https://zenodo.org/doi/10.5281/zenodo.12514622
  :alt: DOI: 10.5281/zenodo.12514622
.. image:: https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey
  :target: http://creativecommons.org/licenses/by-nc-sa/4.0/
  :alt: License: CC BY-NC-SA 4.0
.. image:: https://img.shields.io/readthedocs/nispace
  :target: https://nispace.readthedocs.io/
  :alt: Documentation
.. image:: https://github.com/LeonDLotter/NiSpace/actions/workflows/tests.yml/badge.svg
  :target: https://github.com/LeonDLotter/NiSpace/actions/workflows/tests.yml
  :alt: Tests
.. image:: https://codecov.io/gh/LeonDLotter/NiSpace/branch/dev/graph/badge.svg
  :target: https://codecov.io/gh/LeonDLotter/NiSpace
  :alt: Coverage



*Spatial (alteration) patterns observed in MRI images may often reflect function and dysfunction of underlying biological systems. This applies equally to function and structure, on the surface or in the volumetric space, and to typical as well as disordered brain-anatomical and functional patterns.*

In recent years, several methods have been developed to compare spatial patterns between brain maps. In the simplest case, two brain maps are correlated with each other at the voxel- or parcel-level. The resulting correlation coefficient reflects the degree to which the two maps share a spatial pattern. We refer to this spatial correlation as "*colocalization*". 

The ``NiSpace`` (NeuroImaging Spatial Colocalization Environment) toolbox aims to provide the most comprehensive, yet easy-to-use and flexible framework to date for:

* neuroimaging data retrieval in standard imaging spaces, 
* transformations between imaging spaces, 
* estimation of spatial colocalizations using uni- and multivariate methods, 
* multi-method non-parametric significance testing, 
* and publication-ready visualization.

``NiSpace`` is under development and its `documentation <https://nispace.readthedocs.io/>`_ currently is incomplete. We welcome anyone who would like to give it a try – your feedback is highly appreciated!

**Using an AI assistant?** Point it to `AGENTS.md <https://github.com/LeonDLotter/NiSpace/blob/dev/AGENTS.md>`__: a compact guide to choosing an analysis, the rules for valid inference, and how (not) to interpret colocalizations. It may be useful for humans, too.


How to cite
-----------

There is currently no dedicated toolbox paper for ``NiSpace``; a preprint is expected in 2027. Until then, when you use ``NiSpace`` in your work, please cite:

* ``NiSpace`` Zenodo DOI: `Lotter & Dukart, Zenodo 2024 <https://doi.org/10.5281/zenodo.12514622>`_
* The `application papers <https://nispace.readthedocs.io/en/latest/citation.html#application-papers>`__ in which ``NiSpace``'s core methods were developed.
* The toolboxes and methods you use, e.g., null models (see the `citation page <https://nispace.readthedocs.io/en/latest/citation.html>`__).
* The original sources of the reference data you use. ``NiSpace`` prints them when you fetch a dataset (see `Use & Attribution of third-party data`_).

**Contributors.** ``NiSpace`` is developed by Leon D. Lotter. We thank everyone who contributed to its development:

* Jürgen Dukart (supervision; head of `Biomarker Development @ INM-7, FZJ <https://biomarker.inm7.de>`__)
* Laura Buchloh (evaluation and validation of spatial null models)
* Alfred Al Dawalibi (user interface development)
* Onur Icin (user interface development)
* Rachel Bamberger (testing in applied projects)


Installation
------------

You can install the latest release of ``NiSpace`` (`0.1.0b2 <https://github.com/LeonDLotter/NiSpace/releases>`__, a beta version) in a Python 3.9+ environment (recommended: Python 3.12; 0.1.0b2 is the last version for Python 3.9 and 3.10, the development version and later releases need Python 3.11+) via command line using pip:

.. code-block:: bash

   pip install git+https://github.com/LeonDLotter/NiSpace.git@v0.1.0b2

The development version (``@dev`` instead of ``@v0.1.0b2``) has the newest changes, but its behaviour can change without a release.
For reproducibility, note the installed version (``nispace.__version__``), or install a specific commit:

.. code-block:: bash

   pip install git+https://github.com/LeonDLotter/NiSpace.git@{commit_hash}

``NiSpace`` by default generates null maps with Cornblath spin tests for cortical surface parcellations and with Moran spectral randomization otherwise (e.g. subcortex).
However, some functions, including BrainSMASH/variogram null maps need optional dependences.
Install optional dependencies directly with:

.. code-block:: bash

   pip install "nispace[opt] @ git+https://github.com/LeonDLotter/NiSpace.git@v0.1.0b2"


Use & Attribution of third-party data
-------------------------------------

``NiSpace`` relies on third-party data for its key functionalities. These third-party data include a growing number of brain parcellations and reference datasets.

Reference datasets may be individual brain maps accessible in their original state (then often downloaded directly from the source) and in processed format to optimize them for use in ``NiSpace``. They may also be tabulated data with parcel-wise values for up to thousands of maps. 

Processed maps and table data are hosted in a separate public GitHub repository, licensed under a CC BY-NC-SA 4.0 license. However, individual datasets may be subject to other licenses, which are listed in the metadata of each individual dataset or even map.

.. important::

   When fetching a dataset via the API, ``NiSpace`` will print a detailed description of the dataset to the terminal, including the source DOIs and an explicit request to cite these sources.
   If the dataset is a collection of maps from different sources, e.g. the ``"pet"`` dataset, it will print the license and DOIs associated with each individual map in a table format.

   Most licenses are attribution licenses. That means it is **mandatory** to cite the original source if the data are used in any publication or software.
   If you use 30 PET maps in your work and these PET maps have, in sum, 40 DOIs associated with them, **you have to cite all of these**.

.. important::

   We are very keen on re-publishing data strictly within the use cases permitted through their licenses. Should you feel that we did not do so correctly in an individual case, please `contact me <mailto:leondlotter@gmail.com>`_ and I will remove or adapt the dataset swiftly.


Support & Updates
-----------------

For questions about the toolbox, analysis choices, or if you need help with its application, we recommend opening a new topic on `NeuroStars <https://neurostars.org/>`_ using the tag `"nispace" <https://neurostars.org/tag/nispace>`_.
If you encounter bugs, or would like to request a new feature, dataset, or parcellation, feel free to open a `GitHub issue <https://github.com/LeonDLotter/NiSpace/issues>`_.  

We will post regular updates on new features and releases on `NeuroStars <https://neurostars.org/tags/c/announcements/6/nispace>`__.  
To automatically get notified about new posts, you can create a NeuroStars account and enable notifications for `"the nispace tag" <https://neurostars.org/tag/nispace>`_ (bell icon on the right side).


Other available tools
---------------------

There are of course many other related tools available, of which a few are listed below:

.. list-table::
   :widths: 15 40 15 15 15
   :header-rows: 1

   * - Name
     - Target Problem
     - Significance Testing
     - Volume/Surface
     - Interface
   * - `JuSpace <https://github.com/juryxy/JuSpace>`_
     - Colocalization between nuclear imaging and case-control-difference maps
     - group permutation, null maps
     - volume
     - MATLAB-GUI
   * - `neuromaps <https://netneurolab.github.io/neuromaps/>`_
     - Providing various reference brain maps, as well as advanced imaging space transformation and null map estimation functions
     - null maps
     - surface, volume
     - Python-API
   * - `ENIGMA Toolbox <https://enigma-toolbox.readthedocs.io/>`_
     - Relationships between effect-size maps and various reference datasets
     - null maps
     - surface
     - Python/MATLAB-API
   * - `BrainSpace <https://brainspace.readthedocs.io/>`_
     - Focus on gradient mapping but includes null map generation functions
     - null maps
     - surface, volume
     - Python/MATLAB-API
   * - `Imaging Transcriptomics Toolbox <https://imaging-transcriptomics.readthedocs.io>`_
     - Gene-Set-Enrichment-Analysis on neuroimaging data using Allen Brain Atlas
     - 
     - surface (volume)
     - Python-API
   * - `GAMBA <https://github.com/dutchconnectomelab/GAMBA-MATLAB>`_
     - Gene-Set-Enrichment-Analysis on neuroimaging data using Allen Brain Atlas
     - gene-set permutation, null maps
     - volume (surface)
     - Web-GUI/MATLAB-API
   * - `GCEA <https://github.com/benfulcher/GeneCategoryEnrichmentAnalysis>`_
     - Gene-Set-Enrichment-Analysis on neuroimaging data using Allen Brain Atlas
     - gene-set permutation, null maps
     - volume (surface)
     - MATLAB-API

``NiSpace`` tries to incorporate most of the functionality of these tools in a unified framework. It took many ideas and implementations from the toolboxes listed above. Two prior tools developed by Leon Lotter – `JuSpyce <https://github.com/leondlotter/JuSpyce>`_ (basis for ``NiSpace``, Python) and `ABAnnotate <https://github.com/leondlotter/ABAnnotate>`_ (easy-to-use neuroimaging gene-set enrichment based on `GCEA <https://github.com/benfulcher/GeneCategoryEnrichmentAnalysis>`_, MATLAB) – were discontinued in favor of ``NiSpace``.

.. list-table::
   :widths: 15 40 15 15 15
   :header-rows: 1

   * - Name
     - Target Problem
     - Significance Testing
     - Volume/Surface
     - Interface
   * - `NiSpace <https://github.com/LeonDLotter/NiSpace>`_
     - Colocalization between two or multiple brain maps in single-map, case-control, and set-enrichment settings. Generalizes set-enrichment approach to all kinds of reference maps. Incorporates advanced imaging space transformation through neuromaps. Includes a large range of reference datasets
     - null maps, group permutation, set permutation
     - volume, surface
     - Python-API (GUI planned)


Contact
-------

You can contact me via `email <mailto:leondlotter@gmail.com>`_. For usage questions, please consider opening a topic on NeuroStars (see `Support & Updates`), so that others can benefit from our exchange.



