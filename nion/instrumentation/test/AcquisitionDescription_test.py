import unittest

from nion.instrumentation import AcquisitionDescription


class TestAcquisitionDescriptionClass(unittest.TestCase):

    def test_camera_spec_keeps_a_copy_of_the_frame_parameters(self) -> None:
        frame_parameters = {"exposure_ms": 5.0}
        camera_spec = AcquisitionDescription.CameraSpec("camera", frame_parameters, (AcquisitionDescription.ChannelSpec(None),))
        frame_parameters["exposure_ms"] = 10.0
        self.assertEqual(5.0, camera_spec.frame_parameters["exposure_ms"])


if __name__ == "__main__":
    unittest.main()
