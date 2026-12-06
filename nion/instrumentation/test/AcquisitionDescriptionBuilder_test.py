import time
import typing
import unittest

from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionDescriptionBuilder
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation.test import AcquisitionTestContext
from nion.swift.test import TestContext


# run the executor of the single step of the unit step, and return the shape of the data of each channel. a sequence
# which doesn't finish within 10 s fails the test.
def run_unit_step(unit_step: AcquisitionDescription.UnitStep) -> dict[AcquisitionExecutor.ExecutorChannel, tuple[int, ...]]:
    track_entries = AcquisitionDescriptionBuilder.build_track_entries(unit_step)
    assert len(track_entries) == 1
    executor = track_entries[0].build()
    data_shapes = dict[AcquisitionExecutor.ExecutorChannel, tuple[int, ...]]()

    def handle_update(update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        data_shapes.update({channel: channel_update.data.shape for channel, channel_update in update.channel_updates.items()})

    # the listener delivers the updates until the function returns.
    listener = executor.update_ready_event.listen(handle_update)
    executor.prepare()
    executor.start()
    deadline = time.monotonic() + 10.0
    while not executor.advance():
        if time.monotonic() > deadline:
            executor.abort()
            raise AssertionError("the sequence didn't finish")
    executor.finish()
    return data_shapes


class TestAcquisitionDescriptionBuilderClass(unittest.TestCase):

    def setUp(self) -> None:
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    def test_builder_asks_for_the_listed_processing(self) -> None:
        # an EELS camera offers images and spectra, and the step lists one of them.
        for processing, count in ((None, 4), ("sum_project", 2)):
            with self.subTest(processing=processing):
                with AcquisitionTestContext.test_context(is_eels=True) as test_context:
                    camera_hardware_source = test_context.camera_hardware_source
                    frame_parameters = camera_hardware_source.get_current_frame_parameters()
                    frame_parameters.exposure_ms = 5
                    height, width = camera_hardware_source.get_expected_dimensions(frame_parameters)
                    camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(processing),))
                    data_shapes = run_unit_step(AcquisitionDescription.UnitStep((camera_spec,), burst_count=count))
                    expected_data_shape = (count, width) if processing == "sum_project" else (count, height, width)
                    self.assertEqual({AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id): expected_data_shape}, data_shapes)

    def test_two_cameras_are_refused(self) -> None:
        camera_specs = tuple(AcquisitionDescription.CameraSpec(hardware_source_id, dict(), (AcquisitionDescription.ChannelSpec(None),)) for hardware_source_id in ("ronchigram", "eels"))
        with self.assertRaisesRegex(ValueError, "2 cameras"):
            AcquisitionDescriptionBuilder.build_track_entries(AcquisitionDescription.UnitStep(camera_specs))


if __name__ == "__main__":
    unittest.main()
