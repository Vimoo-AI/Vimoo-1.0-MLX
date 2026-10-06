"""Reference image loading and resizing at the requested output dimensions."""

from PIL import Image
import pytest

from vimoo_mlx.image_processing import cover_crop, load_reference_image, reference_output_size


def test_loaded_path_remains_usable_after_file_closes(tmp_path):
    path = tmp_path / "reference.png"
    Image.new("RGBA", (49, 65), (10, 20, 30, 255)).save(path)
    image = load_reference_image(path)
    assert image.mode == "RGB"
    assert image.size == (49, 65)
    assert image.getpixel((0, 0)) == (10, 20, 30)
    assert cover_crop(image, 64, 48).size == (48, 64)


def test_matching_dimensions_preserve_reference_pixels():
    image = Image.new("RGB", (48, 64), (10, 20, 30))
    image.putpixel((0, 0), (40, 50, 60))
    result = cover_crop(image, 64, 48)
    assert result is not image
    assert result.tobytes() == image.tobytes()


@pytest.mark.parametrize("as_path", [False, True])
def test_reference_orientation_is_applied_once(tmp_path, as_path):
    image = Image.new("RGB", (49, 65), (10, 20, 30))
    image.putpixel((0, 0), (40, 50, 60))
    image.getexif()[274] = 6  # Display rotated 90 degrees clockwise.
    reference = image
    if as_path:
        reference = tmp_path / "rotated.png"
        image.save(reference, exif=image.getexif())
    loaded = load_reference_image(reference)
    assert loaded.size == (65, 49)
    assert loaded.getpixel((64, 0)) == (40, 50, 60)
    assert load_reference_image(loaded).tobytes() == loaded.tobytes()


@pytest.mark.parametrize(
    "size, expected",
    [
        ((3840, 2160), (1280, 720)),
        ((2160, 3840), (720, 1280)),
        ((4000, 4000), (960, 960)),
        ((640, 360), (1280, 720)),
        ((100000, 1), (57600, 16)),
        ((1, 100000), (16, 57600)),
    ],
)
def test_automatic_size_preserves_ratio_with_a_bounded_pixel_budget(size, expected):
    width, height = reference_output_size(Image.new("RGB", size))
    assert (width, height) == expected
    assert width % 16 == height % 16 == 0
    assert 0 < width * height <= 1280 * 720
    if min(size) > 1:
        assert width * height >= 0.95 * 1280 * 720
        assert width / height == pytest.approx(size[0] / size[1], rel=0.02)
