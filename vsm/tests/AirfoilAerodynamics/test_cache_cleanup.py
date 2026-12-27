"""
Test cache cleanup functionality for AirfoilAerodynamics.
"""

import pytest
from datetime import datetime, timedelta
from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics


class TestCacheCleanup:
    """Test cases for cache cleanup functionality."""

    @pytest.fixture
    def cache_dir(self, tmp_path):
        return AirfoilAerodynamics._get_cache_dir(tmp_path)

    def test_cache_cleanup_removes_old_files(self, cache_dir):
        """Test that old cache files are properly cleaned up."""
        # Create a fake old cache file (yesterday's date)
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")
        fake_old_file = cache_dir / f"aerodynamic_cache_{yesterday}_fakehash.pkl"

        # Create the fake old file
        with open(fake_old_file, "w") as f:
            f.write("fake cache data")

        # Verify the file was created
        assert fake_old_file.exists(), "Fake old cache file should exist before cleanup"

        # Trigger cleanup
        AirfoilAerodynamics._cleanup_old_cache_files(cache_dir)

        # Verify the old file was removed
        assert (
            not fake_old_file.exists()
        ), "Old cache file should be removed after cleanup"

    def test_cache_cleanup_preserves_current_files(self, cache_dir):
        """Test that current cache files are preserved during cleanup."""
        # Create a fake current cache file (today's date)
        today = datetime.now().strftime("%Y%m%d")
        fake_current_file = cache_dir / f"aerodynamic_cache_{today}_fakehash.pkl"

        # Create the fake current file
        with open(fake_current_file, "w") as f:
            f.write("fake current cache data")

        # Verify the file was created
        assert (
            fake_current_file.exists()
        ), "Fake current cache file should exist before cleanup"

        # Trigger cleanup
        AirfoilAerodynamics._cleanup_old_cache_files(cache_dir)

        # Verify the current file was preserved
        assert (
            fake_current_file.exists()
        ), "Current cache file should be preserved after cleanup"

        # Clean up the test file
        fake_current_file.unlink()

    def test_cache_cleanup_handles_empty_directory(self, cache_dir):
        """Test that cleanup works when cache directory is empty."""
        # Remove all cache files
        for cache_file in cache_dir.glob("aerodynamic_cache_*.pkl"):
            cache_file.unlink()

        # Trigger cleanup (should not raise an error)
        AirfoilAerodynamics._cleanup_old_cache_files(cache_dir)

        # Test passes if no exception is raised

    def test_cache_cleanup_handles_non_cache_files(self, cache_dir):
        """Test that cleanup ignores non-cache files."""
        # Create a non-cache file
        non_cache_file = cache_dir / "some_other_file.txt"
        with open(non_cache_file, "w") as f:
            f.write("not a cache file")

        # Trigger cleanup
        AirfoilAerodynamics._cleanup_old_cache_files(cache_dir)

        # Verify the non-cache file was preserved
        assert non_cache_file.exists(), "Non-cache files should be preserved"

        # Clean up the test file
        non_cache_file.unlink()

    def test_get_cache_dir_creates_directory(self, tmp_path):
        assert AirfoilAerodynamics._get_cache_dir(tmp_path / "models").is_dir()
