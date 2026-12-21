import unittest

from nion.instrumentation import AcquisitionDescription


class TestAcquisitionDescriptionClass(unittest.TestCase):

    def test_camera_spec_keeps_a_copy_of_the_frame_parameters(self) -> None:
        frame_parameters = {"exposure_ms": 5.0}
        camera_spec = AcquisitionDescription.CameraSpec("camera", frame_parameters, (AcquisitionDescription.ChannelSpec(None),))
        frame_parameters["exposure_ms"] = 10.0
        self.assertEqual(5.0, camera_spec.frame_parameters["exposure_ms"])

    def test_unit_step_needs_a_camera_or_a_scan(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs a camera or a scan"):
            AcquisitionDescription.UnitStep()

    def test_parameterized_step_refuses_invalid_values(self) -> None:
        unit_step = AcquisitionDescription.UnitStep((AcquisitionDescription.CameraSpec("ronchigram", dict(), (AcquisitionDescription.ChannelSpec(None),)),))
        control = AcquisitionDescription.ControlParameter("C10", 0.0)
        scan_field_of_view = AcquisitionDescription.DeviceFrameParameter("scan", "fov_nm")
        cases = (("no value", control, ()), ("two numbers for a control of one", control, ((1e-9, 2e-9),)), ("a device outside the step", scan_field_of_view, ((10.0,),)))
        for description, parameter, values in cases:
            with self.subTest(description=description), self.assertRaises(ValueError):
                AcquisitionDescription.ParameterizedStep(unit_step, parameter, values)

    def test_control_value_refuses_a_wrong_offset_size(self) -> None:
        for description, offset, axis in (("two numbers without an axis", (1e-9, 2e-9), None), ("one number along an axis", (1e-9,), ("x", "y"))):
            with self.subTest(description=description), self.assertRaises(ValueError):
                AcquisitionDescription.ControlValue("stage_position", offset, 0.0, axis)


if __name__ == "__main__":
    unittest.main()
