from __future__ import annotations

import threading
import time
import types
import typing
import unittest

from nion.data import DataAndMetadata
from nion.instrumentation import HardwareSource
from nion.instrumentation import scan_base as ScanBase
from nion.instrumentation import stem_controller as STEMController
from nion.instrumentation.test import AcquisitionTestContext
from nion.swift import DocumentController
from nion.swift.test import TestContext
from nion.ui import Declarative
from nion.utils import Geometry
from nion.utils import Observable
from nion.utils import ReferenceCounting
from nionswift_plugin.nion_instrumentation_ui import ScanControlPanel


class PropertyChangedEventWatcher:
    def __init__(self, model: Observable.ObservableLike, property_name: str) -> None:
        self.listener = model.property_changed_event.listen(ReferenceCounting.weak_partial(PropertyChangedEventWatcher.__handle_property_changed, self))
        self.property_name = property_name
        self.changed = False

    def __enter__(self) -> PropertyChangedEventWatcher:
        return self

    def __exit__(self, exception_type: typing.Optional[typing.Type[BaseException]], value: typing.Optional[BaseException], traceback: typing.Optional[types.TracebackType]) -> typing.Optional[bool]:
        self.listener = None
        return None

    def __handle_property_changed(self, property_name: str) -> None:
        if property_name == self.property_name:
            self.changed = True


class TestScanControlClass(unittest.TestCase):

    def setUp(self):
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    def _test_context(self) -> AcquisitionTestContext.AcquisitionTestContext:
        # subclasses may override this to provide a different configuration
        return AcquisitionTestContext.test_context()

    def _acquire_one(self, document_controller: DocumentController.DocumentController, hardware_source: HardwareSource.HardwareSource) -> None:
        hardware_source.start_playing(sync_timeout=5.0)
        hardware_source.stop_playing(sync_timeout=5.0)
        document_controller.periodic()

    def test_activating_scan_profile_updates_fields(self):
        # test that activating a scan profile updates the fields, only checking fov here
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)
            profile_configuration_model = scan_hardware_source.scan_profiles
            profile_configuration_model.profiles[1].field_width = 123.4
            # test that property changed event is emitted
            with PropertyChangedEventWatcher(model, "fov_str") as watcher:
                profile_configuration_model.active_profile_index = 1
                self.assertTrue(watcher.changed)
                self.assertEqual("123.4", model.fov_str)

    def test_changing_frame_parameters(self):
        # test changing the frame parameters fields; ensure inactive scan profiles are not changed

        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)
            inactive_profile = scan_hardware_source.scan_profiles.profiles[1]

            # test changing pixel time
            frame_parameters = scan_hardware_source.get_current_frame_parameters()
            inactive_profile_values = inactive_profile.write_values_to_dict()
            self.assertAlmostEqual(scan_hardware_source.get_current_frame_parameters().pixel_time_us, float(model.pixel_time_str))
            model.pixel_time_str = "2.5"
            self.assertAlmostEqual(2.5, scan_hardware_source.get_current_frame_parameters().pixel_time_us)
            self.assertNotEqual(frame_parameters.as_dict(), scan_hardware_source.get_current_frame_parameters().as_dict())
            self.assertEqual(inactive_profile_values, inactive_profile.write_values_to_dict())
            # test that property changed event is emitted
            with PropertyChangedEventWatcher(model, "pixel_time_str") as watcher:
                model.pixel_time_str = "2.55"
                self.assertTrue(watcher.changed)

            # test changing fov
            frame_parameters = scan_hardware_source.get_current_frame_parameters()
            inactive_profile_values = inactive_profile.write_values_to_dict()
            self.assertAlmostEqual(scan_hardware_source.get_current_frame_parameters().fov_nm, float(model.fov_str))
            model.fov_str = "123.4"
            self.assertAlmostEqual(123.4, scan_hardware_source.get_current_frame_parameters().fov_nm)
            self.assertNotEqual(frame_parameters.as_dict(), scan_hardware_source.get_current_frame_parameters().as_dict())
            self.assertEqual(inactive_profile_values, inactive_profile.write_values_to_dict())
            # test that property changed event is emitted
            with PropertyChangedEventWatcher(model, "fov_str") as watcher:
                model.fov_str = "123.45"
                self.assertTrue(watcher.changed)

            # test changing width
            frame_parameters = scan_hardware_source.get_current_frame_parameters()
            inactive_profile_values = inactive_profile.write_values_to_dict()
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, int(model.width_str))
            model.width_str = "514"
            self.assertEqual(514, scan_hardware_source.get_current_frame_parameters().pixel_size.width)
            self.assertNotEqual(frame_parameters.as_dict(), scan_hardware_source.get_current_frame_parameters().as_dict())
            self.assertEqual(inactive_profile_values, inactive_profile.write_values_to_dict())
            # test that property changed event is emitted
            with PropertyChangedEventWatcher(model, "width_str") as watcher:
                model.width_str = "512"
                self.assertTrue(watcher.changed)

            # test changing height
            frame_parameters = scan_hardware_source.get_current_frame_parameters()
            inactive_profile_values = inactive_profile.write_values_to_dict()
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, int(model.height_str))
            model.height_str = "515"
            self.assertEqual(515, scan_hardware_source.get_current_frame_parameters().pixel_size.height)
            self.assertNotEqual(frame_parameters.as_dict(), scan_hardware_source.get_current_frame_parameters().as_dict())
            self.assertEqual(inactive_profile_values, inactive_profile.write_values_to_dict())
            # test that property changed event is emitted
            with PropertyChangedEventWatcher(model, "height_str") as watcher:
                model.height_str = "516"
                self.assertTrue(watcher.changed)

            # test changing subscan width
            frame_parameters = scan_hardware_source.get_current_frame_parameters()
            inactive_profile_values = inactive_profile.write_values_to_dict()
            self.assertIsNone(scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override)
            self.assertIsNone(model.subscan_width_str)
            model.subscan_width_str = "128"
            self.assertEqual(128, scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override)
            self.assertEqual("128", model.subscan_width_str)
            self.assertNotEqual(frame_parameters.as_dict(), scan_hardware_source.get_current_frame_parameters().as_dict())
            self.assertEqual(inactive_profile_values, inactive_profile.write_values_to_dict())
            # test that property changed event is emitted
            with PropertyChangedEventWatcher(model, "subscan_width_str") as watcher:
                model.subscan_width_str = "129"
                self.assertTrue(watcher.changed)
            # test clearing the override
            model.subscan_width_str = None
            self.assertIsNone(scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override)
            self.assertIsNone(model.subscan_width_str)

            # test changing rotation
            self.assertAlmostEqual(scan_hardware_source.get_current_frame_parameters().rotation_deg, float(model.rotation_deg_str))
            model.rotation_deg_str = "12.3"
            self.assertAlmostEqual(12.3, scan_hardware_source.get_current_frame_parameters().rotation_deg)
            # test that property changed event is emitted
            with PropertyChangedEventWatcher(model, "rotation_deg_str") as watcher:
                model.rotation_deg_str = "12.4"
                self.assertTrue(watcher.changed)

    def test_width_height_linking(self):
        # test that height field placeholder updates with width when height is empty, and that height syncs/unsyncs properly
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # initial assumptions
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, int(model.width_str))
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, int(model.height_str))
            self.assertTrue(model.width_height_linked)

            # change the width, height should update too
            model.width_str = "600"
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, 600)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, 600)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, int(model.width_str))
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, int(model.width_str))

            # change the height, width should update too
            model.height_str = "500"
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, 500)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, 500)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, int(model.width_str))
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, int(model.height_str))

            # unlink the width and height
            model.width_height_linked = False

            # change the width, height should remain unchanged
            model.width_str = "400"
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, 400)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, 500)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, int(model.width_str))
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, int(model.height_str))

            # change the height, width should remain unchanged
            model.height_str = "300"
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, 400)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, 300)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, int(model.width_str))
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, int(model.height_str))

            # link the width and height. ensure height updates to match width.
            model.width_height_linked = True
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, 400)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, 400)
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, int(model.width_str))
            self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, int(model.height_str))

    def test_subscan_width_placeholder(self):
        # test that the subscan width placeholder tracks the effective subscan width (override or pixel width)
        # and that setting/clearing the override behaves correctly
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # initial assumptions: no override, placeholder tracks pixel width
            self.assertIsNone(model.subscan_width_str)
            self.assertEqual(str(scan_hardware_source.get_current_frame_parameters().pixel_size.width), model.placeholder_subscan_width_str)

            # changing width (with no override) should update the placeholder
            with PropertyChangedEventWatcher(model, "placeholder_subscan_width_str") as watcher:
                model.width_str = "600"
                self.assertTrue(watcher.changed)
                self.assertEqual("600", model.placeholder_subscan_width_str)

            # setting an explicit override should update subscan_width_str and be reflected on the model
            model.subscan_width_str = "200"
            self.assertEqual("200", model.subscan_width_str)
            self.assertEqual(200, scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override)

            # changing width further should not affect the explicit override or its str representation
            model.width_str = "700"
            self.assertEqual("200", model.subscan_width_str)

            # clearing the override falls back to tracking the pixel width again via the placeholder
            model.subscan_width_str = None
            self.assertIsNone(model.subscan_width_str)
            self.assertEqual("700", model.placeholder_subscan_width_str)

    def test_subscan_width_sets_line_pixel_length_while_line_scan_is_on(self):
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)
            scan_panel_controller = ScanControlPanel.ScanPanelController(document_controller, scan_hardware_source)
            widget = Declarative.DeclarativeWidget(document_controller.ui, document_controller.event_loop, scan_panel_controller)
            try:
                self._acquire_one(document_controller, scan_hardware_source)
                model.line_scan_checkbox_checked = True
                line_pixel_length = scan_hardware_source.get_current_frame_parameters().subscan_pixel_size.width
                self.assertEqual(str(line_pixel_length), model.placeholder_subscan_width_str)
                # the subscan width is the line's pixel length, and leaves the subscan's pixel width unchanged.
                model.subscan_width_str = "40"
                self.assertEqual("40", model.subscan_width_str)
                self.assertEqual(40, scan_hardware_source.get_current_frame_parameters().line_scan_pixel_length)
                self.assertEqual(40, scan_hardware_source.get_current_frame_parameters().subscan_pixel_size.width)
                self.assertIsNone(scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override)
                scan_panel_controller.handle_increase_subscan_width(widget)
                self.assertEqual(80, scan_hardware_source.get_current_frame_parameters().line_scan_pixel_length)
                scan_panel_controller.handle_decrease_subscan_width(widget)
                self.assertEqual(40, scan_hardware_source.get_current_frame_parameters().line_scan_pixel_length)
                # with the line scan off, the subscan width is the subscan's pixel width again.
                model.line_scan_checkbox_checked = False
                self.assertIsNone(model.subscan_width_str)
                model.subscan_width_str = "30"
                self.assertEqual(30, scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override)
                self.assertEqual(40, scan_hardware_source.get_current_frame_parameters().line_scan_pixel_length)
            finally:
                widget.close()

    def test_decrease_subscan_width_stops_at_one(self):
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)
            scan_panel_controller = ScanControlPanel.ScanPanelController(document_controller, scan_hardware_source)
            widget = Declarative.DeclarativeWidget(document_controller.ui, document_controller.event_loop, scan_panel_controller)
            try:
                self._acquire_one(document_controller, scan_hardware_source)
                model.subscan_width_str = "1"
                scan_panel_controller.handle_decrease_subscan_width(widget)
                self.assertEqual("1", model.subscan_width_str)
                model.line_scan_checkbox_checked = True
                model.subscan_width_str = "1"
                scan_panel_controller.handle_decrease_subscan_width(widget)
                self.assertEqual("1", model.subscan_width_str)
            finally:
                widget.close()

    def test_increase_decrease_fields(self):
        # test that the scan panel's step buttons work for pixel time, fov, width, height, and subscan width
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            scan_panel_controller = ScanControlPanel.ScanPanelController(document_controller, scan_hardware_source)
            widget = Declarative.DeclarativeWidget(document_controller.ui, document_controller.event_loop, scan_panel_controller)
            try:
                # test increase/decrease pixel time
                initial_pixel_time = scan_hardware_source.get_current_frame_parameters().pixel_time_us
                scan_panel_controller.handle_increase_time(widget)
                self.assertGreater(scan_hardware_source.get_current_frame_parameters().pixel_time_us, initial_pixel_time)
                scan_panel_controller.handle_decrease_time(widget)
                self.assertAlmostEqual(scan_hardware_source.get_current_frame_parameters().pixel_time_us, initial_pixel_time)

                # test increase/decrease fov
                initial_fov = scan_hardware_source.get_current_frame_parameters().fov_nm
                scan_panel_controller.handle_increase_fov(widget)
                self.assertGreater(scan_hardware_source.get_current_frame_parameters().fov_nm, initial_fov)
                scan_panel_controller.handle_decrease_fov(widget)
                self.assertAlmostEqual(scan_hardware_source.get_current_frame_parameters().fov_nm, initial_fov)

                # test increase/decrease width
                initial_width = scan_hardware_source.get_current_frame_parameters().pixel_size.width
                scan_panel_controller.handle_increase_width(widget)
                self.assertGreater(scan_hardware_source.get_current_frame_parameters().pixel_size.width, initial_width)
                scan_panel_controller.handle_decrease_width(widget)
                self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.width, initial_width)

                # test increase/decrease height
                initial_height = scan_hardware_source.get_current_frame_parameters().pixel_size.height
                scan_panel_controller.handle_increase_height(widget)
                self.assertGreater(scan_hardware_source.get_current_frame_parameters().pixel_size.height, initial_height)
                scan_panel_controller.handle_decrease_height(widget)
                self.assertEqual(scan_hardware_source.get_current_frame_parameters().pixel_size.height, initial_height)

                # test increase/decrease subscan width, starting from no override (defaults to pixel width)
                initial_width = scan_hardware_source.get_current_frame_parameters().pixel_size.width
                self.assertIsNone(scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override)
                scan_panel_controller.handle_increase_subscan_width(widget)
                self.assertEqual(scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override, initial_width * 2)
                scan_panel_controller.handle_decrease_subscan_width(widget)
                self.assertEqual(scan_hardware_source.get_current_frame_parameters().subscan_pixel_width_override, initial_width)
            finally:
                widget.close()

    def test_subscan_and_line_scan_checkboxes(self):
        # test that the increase/decrease methods work for pixel time, fov, width, and height
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertFalse(model.subscan_checkbox_checked)
            self.assertFalse(model.line_scan_checkbox_checked)
            self.assertIsNone(scan_hardware_source.get_current_frame_parameters().subscan_fractional_size)

            # acquire one scan
            self._acquire_one(document_controller, scan_hardware_source)

            # enable subscan mode
            with PropertyChangedEventWatcher(model, "subscan_checkbox_checked") as watcher:
                model.subscan_checkbox_checked = True
                self.assertFalse(model.line_scan_checkbox_checked)
                self.assertTrue(watcher.changed)
                self.assertIsNotNone(scan_hardware_source.get_current_frame_parameters().subscan_fractional_size)
                model.subscan_checkbox_checked = False
                self.assertIsNone(scan_hardware_source.get_current_frame_parameters().subscan_fractional_size)

            # enable line scan mode
            with PropertyChangedEventWatcher(model, "line_scan_checkbox_checked") as watcher:
                model.line_scan_checkbox_checked = True
                self.assertFalse(model.subscan_checkbox_checked)
                self.assertTrue(watcher.changed)

    def test_drift_correction_checkbox(self):
        # test that the drift correction checkbox works
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertTrue(model.drift_controls_enabled)
            self.assertFalse(model.drift_checkbox_checked)

            # acquire one scan
            self._acquire_one(document_controller, scan_hardware_source)
            self.assertTrue(model.drift_controls_enabled)

            # enable drift correction
            with PropertyChangedEventWatcher(model, "drift_checkbox_checked") as watcher:
                model.drift_checkbox_checked = True
                self.assertTrue(watcher.changed)
                model.drift_checkbox_checked = False

            # enable drift correction outside model
            with PropertyChangedEventWatcher(model, "drift_checkbox_checked") as watcher:
                scan_hardware_source.drift_enabled = True
                self.assertTrue(watcher.changed)

    def test_drift_interval_settings(self):
        # test that changing the drift interval string works
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertTrue(model.drift_controls_enabled)
            self.assertEqual(model.drift_settings_interval_str, "0")

            # acquire one scan
            self._acquire_one(document_controller, scan_hardware_source)

            # change drift interval
            with PropertyChangedEventWatcher(model, "drift_settings_interval_str") as watcher:
                model.drift_settings_interval_str = "1"
                self.assertTrue(watcher.changed)
                self.assertEqual("1", model.drift_settings_interval_str)
                self.assertEqual(1.0, scan_hardware_source.stem_controller.drift_settings.interval)

            # change drift interval externally
            with PropertyChangedEventWatcher(model, "drift_settings_interval_str") as watcher:
                scan_hardware_source.stem_controller.drift_settings = STEMController.DriftCorrectionSettings(2, STEMController.DriftIntervalUnit.SCAN)
                self.assertTrue(watcher.changed)
                scan_hardware_source.stem_controller.drift_settings = STEMController.DriftCorrectionSettings(0, STEMController.DriftIntervalUnit.FRAME)

            # change the drift units
            with PropertyChangedEventWatcher(model, "drift_settings_interval_units_index") as watcher:
                model.drift_settings_interval_units_index = 1
                self.assertTrue(watcher.changed)
                self.assertEqual(STEMController.DriftIntervalUnit.SCAN, scan_hardware_source.stem_controller.drift_settings.interval_units)
                scan_hardware_source.stem_controller.drift_settings = STEMController.DriftCorrectionSettings(0, STEMController.DriftIntervalUnit.FRAME)

            # change the driver units externally
            with PropertyChangedEventWatcher(model, "drift_settings_interval_units_index") as watcher:
                scan_hardware_source.stem_controller.drift_settings = STEMController.DriftCorrectionSettings(0, STEMController.DriftIntervalUnit.SCAN)
                self.assertTrue(watcher.changed)
                scan_hardware_source.stem_controller.drift_settings = STEMController.DriftCorrectionSettings(0, STEMController.DriftIntervalUnit.FRAME)

    def test_scan_and_abort_button(self):
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertTrue(model.scan_button_enabled)
            self.assertEqual("Scan", model.scan_button_title)
            self.assertFalse(model.scan_abort_button_enabled)
            self.assertEqual("Stopped", model.play_state_text)

            # start playing
            with PropertyChangedEventWatcher(model, "scan_button_title") as watcher:
                with PropertyChangedEventWatcher(model, "scan_abort_button_enabled") as watcher2:
                    with PropertyChangedEventWatcher(model, "play_state_text") as watcher3:
                        try:
                            scan_hardware_source.start_playing(sync_timeout=5.0)
                            scan_hardware_source.get_next_xdatas_to_finish(timeout=5.0)
                            document_controller.periodic()
                            self.assertTrue(watcher.changed)
                            self.assertTrue(watcher2.changed)
                            self.assertTrue(watcher3.changed)
                            self.assertTrue(model.scan_button_enabled)
                            self.assertEqual("Stop", model.scan_button_title)
                            self.assertTrue(model.scan_abort_button_enabled)
                            self.assertTrue(model.record_button_enabled)
                            self.assertFalse(model.record_abort_button_enabled)
                            self.assertEqual("Acquiring", model.play_state_text)
                        except Exception as e:
                            scan_hardware_source.stop_playing(sync_timeout=5.0)
                            raise e

            # stop playing
            with PropertyChangedEventWatcher(model, "scan_button_title") as watcher:
                with PropertyChangedEventWatcher(model, "scan_abort_button_enabled") as watcher2:
                    with PropertyChangedEventWatcher(model, "play_state_text") as watcher3:
                        scan_hardware_source.stop_playing(sync_timeout=5.0)
                        document_controller.periodic()
                        self.assertTrue(watcher.changed)
                        self.assertTrue(watcher2.changed)
                        self.assertTrue(watcher3.changed)
                        self.assertTrue(model.scan_button_enabled)
                        self.assertEqual("Scan", model.scan_button_title)
                        self.assertFalse(model.scan_abort_button_enabled)
                        self.assertTrue(model.record_button_enabled)
                        self.assertFalse(model.record_abort_button_enabled)
                        self.assertEqual("Stopped", model.play_state_text)

            # start playing with button
            try:
                model.handle_scan_button_clicked()
                start_time = time.time()
                while not scan_hardware_source.is_playing and (time.time() - start_time) < 5.0:
                    time.sleep(0.1)
                    document_controller.periodic()
                self.assertTrue(scan_hardware_source.is_playing)
                model.handle_scan_button_clicked()
                start_time = time.time()
                while scan_hardware_source.is_playing and (time.time() - start_time) < 5.0:
                    time.sleep(0.1)
                    document_controller.periodic()
                self.assertFalse(scan_hardware_source.is_playing)
            finally:
                scan_hardware_source.abort_playing(sync_timeout=5.0)

            # start playing with button and abort
            try:
                model.handle_scan_button_clicked()
                start_time = time.time()
                while not scan_hardware_source.is_playing and (time.time() - start_time) < 5.0:
                    time.sleep(0.1)
                    document_controller.periodic()
                self.assertTrue(scan_hardware_source.is_playing)
                model.handle_scan_abort_button_clicked()
                start_time = time.time()
                while scan_hardware_source.is_playing and (time.time() - start_time) < 5.0:
                    time.sleep(0.1)
                    document_controller.periodic()
                self.assertFalse(scan_hardware_source.is_playing)
            finally:
                scan_hardware_source.abort_playing(sync_timeout=5.0)

    def test_record_and_abort_button(self):
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertTrue(model.record_button_enabled)
            self.assertFalse(model.record_abort_button_enabled)

            # start playing with button
            try:
                model.pixel_time_str = "5"  # slow down for testing
                model.handle_scan_button_clicked()
                start_time = time.time()
                while not scan_hardware_source.is_playing and (time.time() - start_time) < 5.0:
                    time.sleep(0.1)
                    document_controller.periodic()
                time.sleep(0.1)
                self.assertTrue(scan_hardware_source.is_playing)
                self.assertTrue(model.record_button_enabled)
                self.assertFalse(model.record_abort_button_enabled)
                # hold the acquisition thread in the first frame update it gives this listener once the record is
                # queued, so that the record cannot finish while the buttons are checked. the held update is usually
                # the view's last one before the record starts. the record is queued on its own thread, which queues
                # the button update for this thread, so run periodic until the update arrives.
                record_held_event = threading.Event()
                record_released_event = threading.Event()

                # called from the acquisition thread
                def handle_data_channel_updated(data_channel_event_args: HardwareSource.DataChannelEventArgs, data_and_metadata: DataAndMetadata.DataAndMetadata) -> None:
                    if scan_hardware_source.is_recording and not record_held_event.is_set():
                        record_held_event.set()
                        record_released_event.wait(10.0)

                data_channel_updated_listener = scan_hardware_source.data_channel_updated_event.listen(handle_data_channel_updated)
                try:
                    with PropertyChangedEventWatcher(model, "record_button_enabled") as watcher:
                        with PropertyChangedEventWatcher(model, "record_abort_button_enabled") as watcher2:
                            model.handle_record_button_clicked()
                            self.assertTrue(record_held_event.wait(10.0), "no frame update after the record was queued")
                            start_time = time.time()
                            while not model.record_abort_button_enabled and (time.time() - start_time) < 10.0:
                                time.sleep(0.01)
                                document_controller.periodic()
                            self.assertTrue(scan_hardware_source.is_recording)
                            self.assertFalse(model.record_button_enabled)
                            self.assertTrue(model.record_abort_button_enabled)
                finally:
                    record_released_event.set()
                    data_channel_updated_listener = None

                # wait for the record to finish and the buttons to be updated
                with PropertyChangedEventWatcher(model, "record_button_enabled") as watcher:
                    with PropertyChangedEventWatcher(model, "record_abort_button_enabled") as watcher2:
                        start_time = time.time()
                        while not model.record_button_enabled and (time.time() - start_time) < 10.0:
                            time.sleep(0.1)
                            document_controller.periodic()
                        self.assertFalse(scan_hardware_source.is_recording)
                        self.assertTrue(model.record_button_enabled)
                        self.assertFalse(model.record_abort_button_enabled)
                model.handle_scan_abort_button_clicked()
                start_time = time.time()
                while scan_hardware_source.is_playing and (time.time() - start_time) < 5.0:
                    time.sleep(0.1)
                    document_controller.periodic()
                self.assertFalse(scan_hardware_source.is_playing)
            finally:
                scan_hardware_source.abort_recording(sync_timeout=5.0)
                scan_hardware_source.abort_playing(sync_timeout=5.0)

    def test_probe_checkbox_and_text(self):
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertFalse(model.probe_position_enabled)
            self.assertEqual("Parked Default", model.probe_state_text)

            # enable probe positioning
            with PropertyChangedEventWatcher(model, "probe_position_enabled") as watcher:
                with PropertyChangedEventWatcher(model, "probe_state_text") as watcher2:
                    model.probe_position_enabled = True
                    self.assertTrue(model.probe_position_enabled)
                    self.assertTrue(watcher.changed)
                    self.assertTrue(watcher2.changed)
                    self.assertEqual("Parked 50%, 50%", model.probe_state_text)

            # change the probe position externally
            with PropertyChangedEventWatcher(model, "probe_state_text") as watcher:
                scan_hardware_source.stem_controller.probe_position = Geometry.FloatPoint(0.25, 0.75)
                self.assertTrue(watcher.changed)
                self.assertEqual("Parked 75%, 25%", model.probe_state_text)

            # change probe state externally
            with PropertyChangedEventWatcher(model, "probe_position_enabled") as watcher:
                with PropertyChangedEventWatcher(model, "probe_state_text") as watcher2:
                    scan_hardware_source.stem_controller.probe_position = None
                    self.assertFalse(model.probe_position_enabled)
                    self.assertTrue(watcher.changed)
                    self.assertTrue(watcher2.changed)
                    self.assertEqual("Parked Default", model.probe_state_text)

    def test_ac_line_sync_checkbox(self):
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertFalse(model.ac_line_sync_enabled)

            with PropertyChangedEventWatcher(model, "ac_line_sync_enabled") as watcher:
                model.ac_line_sync_enabled = True
                self.assertTrue(model.ac_line_sync_enabled)
                self.assertTrue(watcher.changed)
                self.assertTrue(scan_hardware_source.get_current_frame_parameters().ac_line_sync)

    def test_fov_out_of_range(self):
        with self._test_context() as test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = typing.cast(ScanBase.ScanHardwareSource, test_context.scan_hardware_source)
            model = ScanControlPanel.ScanControlPanelModel(scan_hardware_source, document_controller)

            # check assumptions
            self.assertEqual("black", model.fov_label_color)
            self.assertEqual("Maximum field of view: 1600nm", model.fov_label_tool_tip)

            # set fov to out of range value
            with PropertyChangedEventWatcher(model, "fov_label_color") as watcher:
                with PropertyChangedEventWatcher(model, "fov_label_tool_tip") as watcher2:
                    model.fov_str = "2000"
                    document_controller.periodic()
                    self.assertEqual("red", model.fov_label_color)
                    self.assertEqual("Exceeds maximum field of view: 1600nm", model.fov_label_tool_tip)
                    self.assertTrue(watcher.changed)
                    self.assertTrue(watcher2.changed)

            # set fov to nearly out of range value
            with PropertyChangedEventWatcher(model, "fov_label_color") as watcher:
                with PropertyChangedEventWatcher(model, "fov_label_tool_tip") as watcher2:
                    model.fov_str = "1500"
                    document_controller.periodic()
                    self.assertEqual("orange", model.fov_label_color)
                    self.assertEqual("Near maximum field of view: 1600nm", model.fov_label_tool_tip)
                    self.assertTrue(watcher.changed)
                    self.assertTrue(watcher2.changed)
