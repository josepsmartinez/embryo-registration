import cupy as cp


def compute_phase_correlation_3d(image1: cp.ndarray, image2: cp.ndarray):
    f1 = cp.fft.fftn(image1)
    f2 = cp.fft.fftn(image2)

    cross_power = (f1 * cp.conj(f2)) / (cp.abs(f1 * cp.conj(f2)) + 1e-10)
    correlation = cp.fft.ifftn(cross_power).real

    shift = cp.unravel_index(cp.argmax(correlation), correlation.shape)
    shift = cp.array(shift)

    # Handle wrap-around (shifts > half dimension should be negative)
    for i, (s, dim) in enumerate(zip(shift, image1.shape)):
        if s > dim // 2:
            shift[i] = s - dim

    return shift.get()  # Return as numpy array
