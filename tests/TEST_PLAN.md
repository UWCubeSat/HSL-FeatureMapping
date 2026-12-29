# Test plan

Create these tests before declaring coverage complete. Use unittest, temporary directories, deterministic arrays and mocks for Earth Engine, model inference, downloads and plotting. Do not run notebooks or require credentials. Measure statement and branch coverage for Python modules; exclude v1 and v2. Existing tests may satisfy items after verification.

## Shared cases

- [x] Run existing tests and capture baseline and missing lines.
- [ ] Exercise valid, empty, malformed and boundary inputs where meaningful. Check returned values, side effects and expected exceptions.
- [ ] Mock optional dependencies both present and absent, external failures and retry exhaustion. Verify no live service calls.
- [ ] Test file creation, reuse, missing and stale files in temporary directories.
- [ ] Verify CLI parsing and entry points with patched arguments and dependencies.

## Module checklist

### camera.py

- [ ] `camera_effects` — verify normal result and side effects; exercise both outcomes of `config['blur_sigma_px'] > 0`, `downlink_format == 'JPEG'`, `not ok`, `downlink_format == 'PNG'`.
- [ ] `finish_photo` — verify normal result and side effects; exercise both outcomes of `CAMERA_EFFECTS`.
- [ ] `camera_meta` — verify normal result and side effects.
- [ ] `upsample_nodes` — verify normal result and side effects.
- [ ] `render_camera` — verify normal result and side effects; exercise both outcomes of `nearest`.
- [ ] `low_sun` — verify normal result and side effects.
- [ ] `night_signal` — verify normal result and side effects.

### dataset.py

- [ ] `_paths` — verify normal result and side effects; exercise both outcomes of `exception KeyError`.
- [ ] `_read_reference_records` — verify normal result and side effects; exercise both outcomes of `not index_path.is_file()`, `not records`, `not reader.fieldnames or 'lens' not in reader.fieldnames or 'frame_id' not in reader.fieldnames`, `not metadata_path.is_file()`.
- [ ] `read_reference_metadata` — verify normal result and side effects.
- [ ] `archive_reference_records` — verify normal result and side effects.
- [ ] `_write_reference_metadata` — verify normal result and side effects.
- [ ] `save_image_features` — verify normal result and side effects; exercise both outcomes of `features.scores is not None`.
- [ ] `build_search_index` — verify normal result and side effects; exercise both outcomes of `not descriptor_rows`, `len(descriptors) > INDEX_SAMPLE_PER_REFERENCE`, `len(descriptors)`.
- [ ] `build_feature_database` — verify normal result and side effects; exercise both outcomes of `workers < 1`, `workers == 1`, `bgr is None or mask is None`, `backend == 'sift'`.
- [ ] `check_database_ready` — verify normal result and side effects; exercise both outcomes of `not (feature_dir / 'READY').is_file() or not (feature_dir / 'metadata.csv').is_file()`, `not indexes_present`, `exception (OSError, csv.Error, UnicodeError)`.
- [ ] `_reference_archive_current` — verify normal result and side effects; exercise both outcomes of `not path.is_file()`, `exception (KeyError, ValueError, zipfile.BadZipFile)`.
- [ ] `_reference_features_current` — verify normal result and side effects.
- [ ] `_install_paths` — verify normal result and side effects; exercise both outcomes of `exception OSError`, `backup is not None`, `destination.exists()`, `backup.is_dir()`, `destination in installed`, `destination.is_dir()`.
- [ ] `_build_from_references` — verify normal result and side effects.
- [ ] `ensure_feature_database` — verify normal result and side effects; exercise both outcomes of `check_database_ready(features) and _reference_features_current(features) and _reference_archive_current(arc...`, `_reference_archive_current(archive)`.
- [ ] `ensure_test_queries` — verify normal result and side effects; exercise both outcomes of `not (queries / 'index.csv').is_file()`.
- [ ] `refetch_dataset` — verify normal result and side effects.
- [ ] `archive_folder` — verify normal result and side effects; exercise both outcomes of `not source_dir.is_dir()`, `path.is_file() and path not in (archive_path, temporary)`.
- [ ] `fetch_test_query` — verify normal result and side effects; exercise both outcomes of `bgr is None or mask is None`.
- [ ] `fetch_reference_image` — verify normal result and side effects; exercise both outcomes of `bgr is None`.
- [ ] `ref_season` — verify normal result and side effects; exercise both outcomes of `lat >= 0`.
- [ ] `query_season` — verify normal result and side effects; exercise both outcomes of `lat >= 0`.
- [ ] `footprint_land_fraction` — verify normal result and side effects.
- [ ] `surface_class` — verify normal result and side effects; exercise both outcomes of `land_frac < OCEAN_MAX_LAND`, `land_frac > LAND_MIN_LAND`.
- [ ] `in_region` — verify normal result and side effects; exercise both outcomes of `region is None`.
- [ ] `random_points` — verify normal result and side effects; exercise both outcomes of `region is not None`.
- [ ] `fibonacci_points` — verify normal result and side effects.
- [ ] `sun_position` — verify normal result and side effects.
- [ ] `pick_capture_time` — verify normal result and side effects; exercise both outcomes of `len(ok)`.
- [ ] `frame_layout` — verify normal result and side effects.
- [ ] `frames_containing` — verify normal result and side effects; exercise both outcomes of `not pis`, `not n.sum()`.
- [ ] `land_points` — verify normal result and side effects; exercise both outcomes of `exception ModuleNotFoundError`.
- [ ] `build_tiles` — verify normal result and side effects; exercise both outcomes of `len(gap)`, `extra`, `len(chosen) >= n_ocean_tiles`.
- [ ] `reference_plan` — verify normal result and side effects; exercise both outcomes of `len(selected) < MIN_REFERENCE_PER_CLASS`, `len(chosen) < MIN_REFERENCE_PER_CLASS`, `len(selected) >= MIN_REFERENCE_PER_CLASS`, `surface_class(frac) != cls`, `fid in ids or any((math.hypot(*local_xy_km(a, b, r['center_lat'], r['center_lon'])) < separation_km for r i...`.
- [ ] `sample_queries` — verify normal result and side effects; exercise both outcomes of `got < n`, `got == n`, `not in_region(clat, clon, region).all()`, `surface_class(frac) != cls`, `capture is None`.

### earth_engine_api.py

- [ ] `init_earth_engine` — verify normal result and side effects; exercise both outcomes of `ee is None`, `exception ModuleNotFoundError`.
- [ ] EarthEngineRateLimitError construction and defaults.
- [ ] `_rate_limited` — verify normal result and side effects.
- [ ] `ee_call` — verify normal result and side effects; exercise both outcomes of `limited`, `exception Exception`, `limited and attempt >= min(3, retries - 1)`, `attempt == retries - 1 or not any((k in msg for k in _RETRYABLE))`.
- [ ] `composite` — verify normal result and side effects; exercise both outcomes of `reducer == 'median'`.
- [ ] `frame_image` — verify normal result and side effects; exercise both outcomes of `abs(lat) >= LANDSAT_FILL_LAT`.
- [ ] `night_image` — verify normal result and side effects.
- [ ] `hillshade` — verify normal result and side effects.
- [ ] `fetch` — verify normal result and side effects; exercise both outcomes of `EE_MAX_CONCURRENT == 1`.
- [ ] `fetch_retry` — verify normal result and side effects; exercise both outcomes of `exception ee.EEException`, `'memory' not in msg and 'timed out' not in msg and ('too large' not in msg)`.
- [ ] `scene_stats` — verify normal result and side effects.
- [ ] `rgb_of` — verify normal result and side effects.
- [ ] `save_frame` — verify normal result and side effects; exercise both outcomes of `not cv2.imwrite(temporary, image)`.
- [ ] `read_meta` — verify normal result and side effects; exercise both outcomes of `not os.path.exists(path)`.
- [ ] `frame_complete` — verify normal result and side effects; exercise both outcomes of `exception (OSError, ValueError)`.
- [ ] `write_index` — verify normal result and side effects.
- [ ] `ref_meta` — verify normal result and side effects.
- [ ] `download_reference` — verify normal result and side effects; exercise both outcomes of `meta['lighting'] == 'night'`.
- [ ] `land_cover` — verify normal result and side effects; exercise both outcomes of `vals`, `meta['class'] == 'ocean'`, `meta['center_lat'] < -60`.
- [ ] `download_query` — verify normal result and side effects; exercise both outcomes of `meta['lighting'] == 'night'`, `meta['lighting'] == 'sunset'`.
- [ ] `initialize` — verify normal result and side effects.
- [ ] `run_download_jobs` — verify normal result and side effects; exercise both outcomes of `workers < 1`, `not jobs`, `futures`, `submitted < len(jobs)`, `stop`, `label and (completed % 10 == 0 or completed == len(jobs))`, `label`, `exception Exception`, `isinstance(exc, EarthEngineRateLimitError) or _rate_limited(exc)`.
- [ ] `download_reference_images` — verify normal result and side effects; exercise both outcomes of `jobs`, `failures`, `any((record is None for record in records))`, `record.get('lighting') != row['lighting'] or record.get('class') != row['class']`, `data_dir is not None`.
- [ ] `_download_missing` — verify normal result and side effects.
- [ ] `download_queries` — verify normal result and side effects; exercise both outcomes of `failures`, `data_dir is not None`.

### experimentation/analysis_tools.py

- [ ] `use_experiment_data` — verify normal result and side effects.
- [ ] `query_rows` — verify normal result and side effects.
- [ ] `reference_counts` — verify normal result and side effects; exercise both outcomes of `rows.empty`, `'lighting' not in rows`.
- [ ] `wilson_interval` — verify normal result and side effects; exercise both outcomes of `not count`.
- [ ] `summarize` — verify normal result and side effects; exercise both outcomes of `results.empty`, `isinstance(key, tuple)`.
- [ ] `measured_stages` — verify normal result and side effects; exercise both outcomes of `max_features is not None`.
- [ ] `night_transform` — verify normal result and side effects; exercise both outcomes of `method == 'original'`, `method == 'gamma'`, `method == 'clahe'`.
- [ ] `evaluate` — verify normal result and side effects; exercise both outcomes of `rows is None`, `row.get('lighting') == 'night'`, `location`, `shared`.
- [ ] `save_results` — verify normal result and side effects.
- [ ] `results_exist` — verify normal result and side effects.
- [ ] `paired_comparison` — verify normal result and side effects; exercise both outcomes of `discordant`.
- [ ] `load_results` — verify normal result and side effects.
- [ ] `annotated` — verify normal result and side effects; exercise both outcomes of `backend == 'sift'`.
- [ ] `example_pair` — verify normal result and side effects; exercise both outcomes of `result.matched_references`.

### experimentation/camera_cache.py

- [ ] `folder_for` — verify normal result and side effects.
- [ ] `read_json` — verify normal result and side effects; exercise both outcomes of `path.exists()`.
- [ ] `write_json` — verify normal result and side effects.
- [ ] `storage_bytes` — verify normal result and side effects; exercise both outcomes of `not path.exists()`, `path.is_file()`.
- [ ] `signature` — verify normal result and side effects; exercise both outcomes of `path.exists()`, `stat`.
- [ ] `prepare` — verify normal result and side effects; exercise both outcomes of `not archive.exists()`, `not dataset.check_database_ready(features) or not dataset._reference_features_current(features)`, `not (queries / 'index.csv').exists()`, `not (loose / 'index.csv').exists()`, `upgrading`.
- [ ] `prepare_variant` — verify normal result and side effects; exercise both outcomes of `not existed`, `variant != 'separate'`.
- [ ] `build_statistics` — verify normal result and side effects; exercise both outcomes of `not (path / 'READY').exists()`, `variant != 'separate'`, `timing`.
- [ ] `_evaluate_query` — verify normal result and side effects; exercise both outcomes of `loc`, `variant == 'shared'`.
- [ ] `compare_cached` — verify normal result and side effects; exercise both outcomes of `output.exists() and read_json(manifest, {}).get('fingerprint') == fingerprint`.
- [ ] `cached_benchmarks` — verify normal result and side effects; exercise both outcomes of `path.exists() and read_json(meta, {}).get('key') == key`.
- [ ] `fetch_history` — verify normal result and side effects; exercise both outcomes of `log.exists()`, `not frame.empty`, `archive.exists()`, `'download_runs.jsonl' in source.namelist()`.

### experimentation/cloud_tools.py

- [ ] `acquire_cloud_cases` — verify normal result and side effects; exercise both outcomes of `meta['lighting'] == 'night'`, `all((counts.get((*category, i), 0) >= per_bin for i in range(len(BINS))))`, `path.exists()`, `counts.get(group, 0) < per_bin`, `not low <= elevation < high`, `valid.mean() < 0.95`, `index is None`.
- [ ] `evaluate_cloud_cases` — verify normal result and side effects; exercise both outcomes of `location`.

### experimentation/dataset_tools.py

- [ ] `check_lenses` — verify normal result and side effects; exercise both outcomes of `not archive.exists()`, `not rows or any((int(r['gsd_m']) != dataset.LENSES[r['lens']] for r in rows))`.
- [ ] `query_inventory` — verify normal result and side effects; exercise both outcomes of `any((not np.isclose(float(r['focal_px']), expected[r['lens']]) for r in records))`.
- [ ] `coverage` — verify normal result and side effects.
- [ ] `cached_coverage` — verify normal result and side effects; exercise both outcomes of `path.exists() and read_json(meta, {}).get('key') == key`.
- [ ] `region_points` — verify normal result and side effects; exercise both outcomes of `path.exists() and read_json(meta, {}).get('key') == key`.
- [ ] `region_raster` — verify normal result and side effects; exercise both outcomes of `region is None`, `path.exists() and read_json(meta, {}).get('key') == key`.
- [ ] `camera_overlay` — verify normal result and side effects.
- [ ] `benchmark_features` — verify normal result and side effects; exercise both outcomes of `backend == 'sift'`.
- [ ] `benchmark_fetch` — verify normal result and side effects; exercise both outcomes of `failures`.

### experimentation/observation_tools.py

- [ ] `_rotation` — verify normal result and side effects.
- [ ] `cue_trials` — verify normal result and side effects; exercise both outcomes of `cue is None`, `not ((x < 0.25 * w or x > 0.75 * w) and (y < 0.25 * h or y > 0.75 * h) and (cue['area_fraction'] <= 0.1))`, `plan is None`, `backend == 'sift'`.
- [ ] `success_model_from_results` — verify normal result and side effects.
- [ ] `geographic_trials` — verify normal result and side effects; exercise both outcomes of `plan`, `candidates`, `distances[index] <= radius`, `choice['camera'] == 'FOUND'`.

### experimentation/query_experiments.py

- [ ] ReferenceCandidate construction and defaults.
- [ ] ChallengingQuery construction and defaults.
- [ ] `rank_reference_candidates` — verify normal result and side effects; exercise both outcomes of `backend == 'sift'`, `match.transform_3x3 is not None`.
- [ ] `find_challenging_queries` — verify normal result and side effects; exercise both outcomes of `query_ids is not None and row['query_id'] not in query_ids`, `saved is None`, `no_prior.ground_location is not None`, `cue is None`, `not corner or cue['area_fraction'] > 0.1`, `location`.

### experimentation/reference_variants.py

- [ ] `product_location` — verify normal result and side effects; exercise both outcomes of `(root / 'READY').exists() and manifest.exists() and (read_json(manifest, {}).get('key') != key)`.
- [ ] `_read_image` — verify normal result and side effects; exercise both outcomes of `image is None`.
- [ ] `_metadata` — verify normal result and side effects; exercise both outcomes of `any((int(row['gsd_m']) != dataset.LENSES[row['lens']] for row in rows))`, `not all((any((r['lens'] == lens for r in rows)) for lens in ('FOUND', 'LOST')))`.
- [ ] `_write_record` — verify normal result and side effects; exercise both outcomes of `not cv2.imwrite(str(base.with_name(base.name + suffix)), image)`.
- [ ] `_mosaic` — verify normal result and side effects.
- [ ] `build_variant` — verify normal result and side effects; exercise both outcomes of `variant == 'separate'`, `variant not in ('mosaic', 'shared')`, `(root / 'READY').exists()`, `root.exists()`, `not (root / 'product_manifest.json').exists()`, `variant == 'mosaic'`.

### experimentation/success_experiments.py

- [ ] `split_evaluation_queries` — verify normal result and side effects.
- [ ] `label_position_result` — verify normal result and side effects; exercise both outcomes of `result.ground_location is None`, `error_km <= tolerance_km`.
- [ ] `build_success_model` — verify normal result and side effects.
- [ ] `evaluate_success_model` — verify normal result and side effects.
- [ ] `_translated_query` — verify normal result and side effects.
- [ ] `evaluate_random_attitude_caps` — verify normal result and side effects; exercise both outcomes of `not caps_deg or directions_per_query < 1 or any((cap < 0 for cap in caps_deg))`, `selected is not None`, `eligible_caps`, `not final or final['correct_fix_rate'] <= 0 or final['wrong_fix_rate'] > baseline_final.get('wrong_fix_rate...`, `all((result.ground_location is None for result in baseline)) and detect_land_patch(image) is None`, `selected is None or tuning_rates[candidate]['correct_fix_rate'] > results[selected_backend]['tuning'][selec...`, `selected is None`, `moved_mask[cy, cx] == 0`, `total`.

### feature_mapping.py

- [ ] `FeatureSet.__post_init__` — verify normal result and side effects; exercise both outcomes of `points.ndim != 2 or points.shape[1] != 2`, `descriptors.ndim != 2 or len(descriptors) != len(points)`, `self.backend not in ('sift', 'splg')`, `len(self.image_size_xy) != 2 or min(self.image_size_xy) <= 0`, `self.scores is not None and np.asarray(self.scores).shape != (len(points),)`.
- [ ] MatchResult construction and defaults.
- [ ] SIFTConfig construction and defaults.
- [ ] SuperPointConfig construction and defaults.
- [ ] VerifiedReferenceMatch construction and defaults.
- [ ] `_gray` — verify normal result and side effects; exercise both outcomes of `image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8`.
- [ ] `extract_sift` — verify normal result and side effects; exercise both outcomes of `config.max_features < 1 or config.clahe_clip_limit <= 0 or (not 0 < config.ratio_threshold < 1) or (config....`, `mask is not None and mask.shape != gray.shape`, `descriptors is None`, `valid_mask is None`.
- [ ] `extract_splg` — verify normal result and side effects; exercise both outcomes of `config.max_keypoints < 1`, `valid_mask is not None and np.asarray(valid_mask).shape != gray.shape`, `valid_mask is not None`, `exception ImportError`, `torch.cuda.is_available()`.
- [ ] `_match_sift_features` — verify normal result and side effects; exercise both outcomes of `query.backend != 'sift' or reference.backend != 'sift'`, `query.descriptors.shape[1:] != reference.descriptors.shape[1:]`, `len(query.descriptors) < 2 or len(reference.descriptors) < 2`, `len(good) < 4`, `affine is not None`, `transform is None`, `transform is not None and inliers.any()`, `config.scale_range[0] < scale < config.scale_range[1] and abs(rotation_deg) < config.max_rotation_deg`, `mask is None`.
- [ ] `LightGlueMatcher.__init__` — verify normal result and side effects; exercise both outcomes of `exception ImportError`, `torch.cuda.is_available()`.
- [ ] `LightGlueMatcher.match` — verify normal result and side effects; exercise both outcomes of `query.backend != 'splg' or reference.backend != 'splg'`, `len(pairs) < 4`, `affine is not None`, `transform is not None and inliers.any()`, `mask is None`, `transform is None`.
- [ ] `_feature_metadata` — verify normal result and side effects.
- [ ] `_shortlist_reference_ids` — verify normal result and side effects; exercise both outcomes of `not len(query_descriptors) or not len(indexed)`, `allowed_ids is not None`, `not len(indexed)`.
- [ ] `_match_database` — verify normal result and side effects; exercise both outcomes of `limit < 1 or prior_radius_km < 0`, `rough_position is not None`, `backend == 'splg'`, `backend == 'sift'`, `'scores' in data`.
- [ ] `sift` — verify normal result and side effects.
- [ ] `splg` — verify normal result and side effects.
- [ ] `cluster_places` — verify normal result and side effects; exercise both outcomes of `distance <= tolerance`.
- [ ] `_unit_vector` — verify normal result and side effects.
- [ ] `confident_place` — verify normal result and side effects; exercise both outcomes of `not groups`, `len(groups) > 1`, `best['score'] >= min_inliers and best['score'] >= min_ratio * max(runner_up, 1)`.

### geometry.py

- [ ] `Attitude.__post_init__` — verify normal result and side effects; exercise both outcomes of `not np.all(np.isfinite(values))`, `norm <= 1e-12`.
- [ ] `Attitude.from_xyzw` — verify normal result and side effects; exercise both outcomes of `len(values) != 4`.
- [ ] `Attitude.as_xyzw` — verify normal result and side effects.
- [ ] `GroundLocation.__post_init__` — verify normal result and side effects; exercise both outcomes of `not math.isfinite(self.latitude_deg) or not -90 <= self.latitude_deg <= 90`, `not math.isfinite(self.longitude_deg) or not -180 <= self.longitude_deg <= 180`.
- [ ] `SatellitePosition.__post_init__` — verify normal result and side effects; exercise both outcomes of `not math.isfinite(self.altitude_km) or self.altitude_km < 0`.
- [ ] `normalize` — verify normal result and side effects; exercise both outcomes of `not np.isfinite(magnitude) or magnitude <= 1e-12`.
- [ ] `normalize_quaternion` — verify normal result and side effects; exercise both outcomes of `values.shape != (4,) or not np.all(np.isfinite(values))`, `magnitude <= 1e-12`.
- [ ] `quaternion_multiply` — verify normal result and side effects.
- [ ] `quaternion_rotate` — verify normal result and side effects.
- [ ] `quaternion_from_matrix` — verify normal result and side effects; exercise both outcomes of `m.shape != (3, 3) or not np.all(np.isfinite(m))`, `trace > 0`, `index == 0`, `index == 1`.
- [ ] `geodetic_to_ecef` — verify normal result and side effects.
- [ ] `unit_vec` — verify normal result and side effects.
- [ ] `km_between` — verify normal result and side effects.
- [ ] `local_xy_km` — verify normal result and side effects.
- [ ] `local_to_geo` — verify normal result and side effects.
- [ ] `frame_wkt` — verify normal result and side effects.
- [ ] `frame_crs` — verify normal result and side effects.
- [ ] `camera_axes` — verify normal result and side effects.
- [ ] `pix_to_geo` — verify normal result and side effects; exercise both outcomes of `points.ndim != 2 or points.shape[1] != 2`, `metadata.get('projection') == 'camera'`.
- [ ] `geo_to_pix` — verify normal result and side effects; exercise both outcomes of `latitude.shape != longitude.shape`, `metadata.get('projection') == 'camera'`, `abs(determinant) < 1e-12`.
- [ ] `ref_to_photo` — verify normal result and side effects.
- [ ] `normalize_camera` — verify normal result and side effects; exercise both outcomes of `camera not in CAMERA_TO_BODY`.
- [ ] `nadir_body_to_ecef` — verify normal result and side effects.
- [ ] `rotation_between` — verify normal result and side effects; exercise both outcomes of `magnitude > 1e-10`, `angle < 1e-10`.
- [ ] `correction_to_ecef_direction` — verify normal result and side effects; exercise both outcomes of `isinstance(current_body_to_ecef, Attitude)`.
- [ ] `pixel_direction_body` — verify normal result and side effects; exercise both outcomes of `not math.isfinite(focal_px) or focal_px <= 0`.
- [ ] `slew_minutes` — verify normal result and side effects.
- [ ] `iss_drift_margin_deg` — verify normal result and side effects.
- [ ] `horizon_angle_deg` — verify normal result and side effects; exercise both outcomes of `altitude_km < 0 or not math.isfinite(altitude_km)`.
- [ ] `ellipsoid_visible` — verify normal result and side effects.
- [ ] `tangent_random_correction` — verify normal result and side effects; exercise both outcomes of `not math.isfinite(max_angle_deg) or max_angle_deg < 0`.
- [ ] `detect_land_patch` — verify normal result and side effects; exercise both outcomes of `image.ndim != 3 or image.shape[2] != 3 or image.size == 0`, `not components`, `area_fraction >= 0.8`.
- [ ] `map_transform` — verify normal result and side effects.

### main.py

- [ ] Request construction and defaults.
- [ ] Result construction and defaults.
- [ ] `load_runtime` — verify normal result and side effects; exercise both outcomes of `success_path.is_file()`, `sweep_path.is_file()`.
- [ ] `_read_query_image` — verify normal result and side effects; exercise both outcomes of `bgr is None`.
- [ ] `serialize_result` — verify normal result and side effects; exercise both outcomes of `result.ground_location`, `result.position.ground_location is not None`.
- [ ] `run_pipeline` — verify normal result and side effects; exercise both outcomes of `request.dataset not in ('mini', 'full')`, `request.current_camera not in ('FOUND', 'LOST')`, `request.backend not in ('sift', 'splg')`, `position.ground_location is not None`, `request.rough_position is None`.
- [ ] `_parser` — verify normal result and side effects.
- [ ] `main` — verify normal result and side effects; exercise both outcomes of `args.rough_position`.

### position.py

- [ ] PositionResult construction and defaults.
- [ ] `_query_center_in_reference` — verify normal result and side effects.
- [ ] `identify_position` — verify normal result and side effects; exercise both outcomes of `matcher is None`, `confident is None`, `backend == 'sift'`, `match.transform_3x3 is None or match.inlier_count < 4`, `backend == 'splg'`, `len(groups) > 1`, `groups`.

### redirection.py

- [ ] `choose_validated_attitude_cap` — verify normal result and side effects; exercise both outcomes of `sweep.get('status') != 'complete' or sweep.get('selected_max_angle_deg') is None`.
- [ ] `recommend_geographic_target` — verify normal result and side effects; exercise both outcomes of `not candidates`, `surface not in ('land', 'coast')`, `distance_km > horizon_radius or not ellipsoid_visible(satellite_ecef, target_lat, target_lon)`, `clearance <= 0`.
- [ ] `_feature_coverage` — verify normal result and side effects; exercise both outcomes of `not len(points)`.
- [ ] `recommend_image_cue` — verify normal result and side effects; exercise both outcomes of `cue is None`.
- [ ] `redirect` — verify normal result and side effects; exercise both outcomes of `cue is not None`, `satellite_position is not None`, `validated_cap is None`.

### success_model.py

- [ ] `success_estimate` — verify normal result and side effects; exercise both outcomes of `isinstance(groups, list)`, `matches`.
- [ ] `compare_backends` — verify normal result and side effects.
- [ ] `choose_backend_and_camera` — verify normal result and side effects; exercise both outcomes of `best['n'] == 0`.

## Completion checks

- [x] Run the complete unittest suite under coverage with branch tracking.
- [ ] Inspect missing lines and branches, add targeted tests, and repeat until all reachable code is covered.
- [ ] Document any genuinely unreachable branches and remaining gaps explicitly.
- [ ] Review the diff for unrelated changes.

## Current results

The current suite passes 85 tests with 72% combined statement and branch coverage. The full-coverage target remains open. The version folders are excluded.

### feature_database.py

- [ ] `_write_reference_metadata` — verify results and file side effects.
- [ ] `save_image_features` — verify results and file side effects; exercise both outcomes of `features.scores is not None`.
- [ ] `build_search_index` — verify results and file side effects; exercise both outcomes of `not descriptor_rows`, `len(descriptors) > INDEX_SAMPLE_PER_REFERENCE`, `len(descriptors)`.
- [ ] `build_feature_database` — verify results and file side effects; exercise both outcomes of `workers < 1`, `workers == 1`, `bgr is None or mask is None`.
- [ ] `check_database_ready` — verify results and file side effects; exercise both outcomes of `not (feature_dir / 'READY').is_file() or not (feature_dir / 'metadata.csv').is_file()`, `not indexes_present`.
- [ ] `_reference_features_current` — verify results and file side effects.
