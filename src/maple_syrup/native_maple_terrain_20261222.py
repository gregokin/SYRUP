"""Exact accepted current MAPLE 4b90cba (2026-12-22) for the imported-elevation terrain profile.

Additive source profile only, built from Root's genuine export/materialize/verify of the committed Git archive
selection (src/maple + pyproject) of MAPLE 4b90cbaf31bf611e318fa2995bd161a97e92b6ca; reference bundle and manifest below.
Historical descriptors and the native9f default keep their pins. The native `ResolvedCasePackage` of this source
carries the derived `fixed_base_admission` record; `native_case_profile` validates it (the periodic-ramp
aerodynamic-detrending route of the planar fixed bed is native WIND support and is refused for SYRUP hydrology).
Source/metadata compatibility only: no physical, backend, restart, checkpoint, migration or C64 qualification.
"""
from types import MappingProxyType

PROFILE_NAME = "native_maple_terrain_20261222_case_latitude_cpu_v1"
CUDA_PROFILE_NAME = "native_maple_terrain_20261222_case_latitude_cuda_v1"
DENSE_PROFILE_NAME = "native_maple_terrain_20261222_dense_cpu_v1"
DENSE_CUDA_PROFILE_NAME = "native_maple_terrain_20261222_dense_cuda_v1"
REFERENCE_BUNDLE_ID = 'eb5779e933a7656b3aae49ba68b66fa18d22d7a22b956ab65e0c233f1ba4f187'
REFERENCE_MANIFEST_SHA256 = '8d37bd03f253fd1e166b7b58f99097d9f7c15ec69ede9dbc00aa32f925740a84'
#: Native fixed-base admission routes (`maple.core.parameters.fixed_base.fixed_base_admission_record`) this SYRUP
#: profile accepts: the raster base and the planar routes that predate the 2026-12-22 periodic ramp. Never widened
#: silently; `periodic_ramp_aerodynamic_detrending` is refused before native compilation.
ADMITTED_FIXED_BASE_ROUTES = ("raster_base", "flat_plane", "ramp_along_nonperiodic_axes_only")
_PINS = {'commit': '4b90cbaf31bf611e318fa2995bd161a97e92b6ca',
 'package_digest': '273e62b5b8e84d2df158d4ca42bc12e7841d739a56865894b86d5cc447ce21cf',
 'project_digest': '10bc48685f919d7c9e01e8369d84d2df98147aa401dd168dea7a805932769c41',
 'archive_sha256': '41e2376a8927572aa24857b901ba8e467317b6448de817368390b4169cf3adad',
 'pyproject_sha256': '8779c55d823bf610da9c9f087c7d5eaaf8d276bfbdc6fb428726e4e7c06350be',
 'distribution_sha256': {'METADATA': 'dc1b5653aab75868578b7d478b3d015b146ba1fe4ea4907cc26d806d68120cca',
                         'WHEEL': 'b59a1e1a3b56c5645f769944ec4ddde3954f94b3509ef6ca8989f1ee0c00cbc0',
                         'top_level.txt': '08ab2a56c8503c742c762013475ad2955377d2001a9fc03e4e8bc22e09af0844',
                         'entry_points.txt': '9430d41e28e96a53fa455b84c6a4b6122484d21e6ce8151c6c40854db190c870'},
 'package_file_count': 470,
 'compiled_fields': ('case_path',
                     'processed_path',
                     'diagnostics_path',
                     'provenance_path',
                     'case_name',
                     'code_version',
                     'config',
                     'topography',
                     'grain_mixture',
                     'coordinates',
                     'voxel_column',
                     'active_layer',
                     'committed_topography',
                     'sediment_ledger',
                     'vegetation',
                     'sediment_availability_spec',
                     'sediment_availability',
                     'water_initial_depth_spec',
                     'water',
                     'threshold_modifier_spec',
                     'threshold_modifier_state',
                     'stratigraphy',
                     'initial_mobile_seed_spec',
                     'initial_mobile_state',
                     'case_import',
                     'import_sources',
                     'masks',
                     'transform_logs',
                     'masks_path',
                     'topography_result',
                     'expected_total_mass_by_class_kg',
                     'expected_mass_by_cell_class_kg',
                     'expected_mass_by_level_class_kg',
                     'provenance_record',
                     'compile_seconds',
                     'location',
                     'regional_slope',
                     'regional_slope_result',
                     'roughness_ownership',
                     'fixed_base_spec',
                     'fixed_base',
                     'fixed_base_source',
                     'fixed_base_admission',
                     'fixed_base_load_admission',
                     'leaf_vegetation',
                     'domain_spec',
                     'domain',
                     'domain_admission',
                     'domain_load_admission'),
 'resolved_fields': ('config',
                     'topography',
                     'grain_mixture',
                     'stratigraphy',
                     'threshold_modifiers',
                     'vegetation',
                     'sediment_availability',
                     'initial_mobile_seed',
                     'water_initial_depth',
                     'prescribed_external_shear',
                     'requested_diagnostics',
                     'movie_request',
                     'wind_record',
                     'case_import',
                     'import_sources',
                     'case_yaml_path',
                     'model_yaml_path',
                     'wind_yaml_path',
                     'location',
                     'regional_slope',
                     'roughness_ownership',
                     'slope_yaml_path',
                     'slope_yaml_sha256',
                     'fixed_base',
                     'domain',
                     'fixed_base_admission')}
_PINS["distribution_sha256"] = MappingProxyType(_PINS["distribution_sha256"])
PINS = MappingProxyType(_PINS)
del _PINS
