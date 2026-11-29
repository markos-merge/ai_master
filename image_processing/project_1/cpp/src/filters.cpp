// 2-D filtering exposed to Python. Build from cpp/ with ./build.sh.

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

enum class BoundaryPolicy
{
	Constant = 0,  // zero padding
	Edge = 1,      // replicate the outermost pixel
	Reflect = 2,   // mirror without repeating the edge pixel
	Valid = 3,     // no padding, the result is smaller
	Untouched = 4, // filter the interior only, copy the border through
};

std::pair< int, int > getNewImageSize( int filter_h, int filter_w, int h, int w,
                                       BoundaryPolicy policy )
{
	switch ( policy ) {
	case BoundaryPolicy::Constant:
		[[fallthrough]];
	case BoundaryPolicy::Edge:
		[[fallthrough]];
	case BoundaryPolicy::Reflect:
		[[fallthrough]];
	case BoundaryPolicy::Untouched:
		return std::make_pair( h, w );
	case BoundaryPolicy::Valid:
		return std::make_pair( h - filter_h + 1, w - filter_w + 1 );
	default:
		throw std::runtime_error( "Invalid boundary policy" );
	}
}

// Half-open range [start, end) of pixels whose whole filter support lies inside
// [0, n). Same-size policies cover the whole range; Valid/Untouched keep only
// the interior and leave the border to be cropped or copied.
std::pair< int, int > getStartEnd( BoundaryPolicy policy, int n, int filter_size )
{
	int const off  = filter_size / 2;
	int const tail = filter_size - 1 - off;

	switch ( policy ) {
	case BoundaryPolicy::Constant:
		[[fallthrough]];
	case BoundaryPolicy::Edge:
		[[fallthrough]];
	case BoundaryPolicy::Reflect:
		return std::make_pair( 0, n );
	case BoundaryPolicy::Valid:
		[[fallthrough]];
	case BoundaryPolicy::Untouched:
		return std::make_pair( off, n - tail );
	default:
		throw std::runtime_error( "Invalid boundary policy" );
	}
}

// Mirror i into [0, n) without repeating the edge pixel: with n == 3,
// -1 -> 1, -2 -> 2, 3 -> 1.
int reflectIndex( int i, int n )
{
	if ( n <= 1 )
		return 0;
	int const period = 2 * ( n - 1 );
	i %= period;
	if ( i < 0 )
		i += period;
	return i < n ? i : period - i;
}

// Source pixel for (i, j), applying the boundary policy when it falls outside.
double getPixel( std::uint8_t const *ptr, int i, int j, int channel, int h, int w,
                 std::array< int, 3 > const &strides, BoundaryPolicy policy )
{
	switch ( policy ) {
	case BoundaryPolicy::Constant:
		if ( i < 0 || i >= h || j < 0 || j >= w )
			return 0.0;
		break;
	case BoundaryPolicy::Edge:
		i = std::clamp( i, 0, h - 1 );
		j = std::clamp( j, 0, w - 1 );
		break;
	case BoundaryPolicy::Reflect:
		i = reflectIndex( i, h );
		j = reflectIndex( j, w );
		break;
	case BoundaryPolicy::Valid:
		[[fallthrough]];
	case BoundaryPolicy::Untouched:
		// Callers only ask for pixels whose whole support is in range.
		if ( i < 0 || i >= h || j < 0 || j >= w )
			return 0.0;
		break;
	}

	int const index = i*strides[2] + j*strides[1] + channel*strides[0];
	return static_cast< double >( ptr[index] );
}

// Correlation of the filter with the neighbourhood centred on (i, j).
std::uint8_t convolveOnPixel( int i, int j, int channel, int h, int w,
                              std::array< int, 3 > const &strides, BoundaryPolicy policy,
                              std::uint8_t const *img_ptr, Eigen::MatrixXd const &filter )
{
	int const f_h   = static_cast< int >( filter.rows() );
	int const f_w   = static_cast< int >( filter.cols() );
	int const off_h = f_h / 2;
	int const off_w = f_w / 2;

	double acc = 0.0;
	for ( int f_i = 0; f_i < f_h; ++f_i ) {
		for ( int f_j = 0; f_j < f_w; ++f_j ) {
			acc += filter( f_i, f_j ) *
			       getPixel( img_ptr, i + f_i - off_h, j + f_j - off_w, channel, h, w,
			                 strides, policy );
		}
	}

	return static_cast< std::uint8_t >( std::clamp( std::lround( acc ), 0L, 255L ) );
}

// Do convolution without im2col.
py::array_t< std::uint8_t > convolve_with_filter(
    py::array_t< std::uint8_t, py::array::c_style | py::array::forcecast > image,
    Eigen::MatrixXd const &filter, int boundary )
{
	if ( boundary < 0 || boundary > 4 )
		throw std::runtime_error( "Invalid boundary policy" );

	auto const img_info = image.request();
	if ( img_info.ndim != 2 && img_info.ndim != 3 )
		throw std::runtime_error( "image must be (H, W) or (H, W, C)" );

	int const height   = static_cast< int >( img_info.shape[0] );
	int const width    = static_cast< int >( img_info.shape[1] );
	int const channels = img_info.ndim == 3 ? static_cast< int >( img_info.shape[2] ) : 1;
	if ( height <= 0 || width <= 0 || channels <= 0 )
		throw std::runtime_error( "image must not be empty" );

	int const f_h = static_cast< int >( filter.rows() );
	int const f_w = static_cast< int >( filter.cols() );
	if ( f_h <= 0 || f_w <= 0 )
		throw std::runtime_error( "filter must not be empty" );

	auto const mode = static_cast< BoundaryPolicy >( boundary );

	auto [new_h, new_w] = getNewImageSize( f_h, f_w, height, width, mode );
	if ( new_h <= 0 || new_w <= 0 )
		throw std::runtime_error( "filter larger than image" );

	// strides[0] = channel, [1] = column, [2] = row (all in bytes).
	std::array< int, 3 > const strides{
		img_info.ndim == 3 ? static_cast< int >( img_info.strides[2] ) : 1,
		static_cast< int >( img_info.strides[1] ),
		static_cast< int >( img_info.strides[0] ) };

	std::uint8_t const *img_ptr = static_cast< std::uint8_t const * >( img_info.ptr );

	std::vector< py::ssize_t > out_shape{ new_h, new_w };
	if ( img_info.ndim == 3 )
		out_shape.push_back( channels );

	py::array_t< std::uint8_t > out( out_shape );
	auto *dst = static_cast< std::uint8_t * >( out.mutable_data() );

	// Untouched keeps the original border: start from a copy of the image.
	if ( mode == BoundaryPolicy::Untouched ) {
		std::size_t const row_bytes = static_cast< std::size_t >( width ) * channels;
		for ( int i = 0; i < height; ++i ) {
			std::memcpy( dst + static_cast< std::size_t >( i ) * row_bytes,
			             img_ptr + static_cast< std::size_t >( i ) * img_info.strides[0],
			             row_bytes );
		}
	}

	auto [h_start, h_end] = getStartEnd( mode, height, f_h );
	auto [w_start, w_end] = getStartEnd( mode, width, f_w );

	// Valid crops the border, so its output starts at 0; Untouched keeps the
	// original size, so its interior must be written at the original offset.
	int const out_row0 = ( mode == BoundaryPolicy::Untouched ) ? 0 : h_start;
	int const out_col0 = ( mode == BoundaryPolicy::Untouched ) ? 0 : w_start;

	for ( int i = h_start; i < h_end; ++i ) {
		for ( int j = w_start; j < w_end; ++j ) {
			std::size_t const base = ( static_cast< std::size_t >( i - out_row0 ) * new_w +
			                           ( j - out_col0 ) ) * channels;
			for ( int c = 0; c < channels; ++c ) {
				dst[base + c] = convolveOnPixel( i, j, c, height, width, strides, mode,
				                                 img_ptr, filter );
			}
		}
	}

	return out;
}

py::array_t< std::uint8_t > downsample2(
    py::array_t< std::uint8_t, py::array::c_style | py::array::forcecast > image )
{
	auto const img_info = image.request();
	if ( img_info.ndim != 2 && img_info.ndim != 3 )
		throw std::runtime_error( "image must be (H, W) or (H, W, C)" );

	int const height   = static_cast< int >( img_info.shape[0] );
	int const width    = static_cast< int >( img_info.shape[1] );
	int const channels = img_info.ndim == 3 ? static_cast< int >( img_info.shape[2] ) : 1;
	if ( height <= 0 || width <= 0 || channels <= 0 )
		throw std::runtime_error( "image must not be empty" );

	if ( height % 2 != 0 || width % 2 != 0 )
		throw std::runtime_error( "image height and width must be even" );

	// strides[0] = channel, [1] = column, [2] = row (all in bytes).
	[[maybe_unused]] std::array< int, 3 > const strides{
		img_info.ndim == 3 ? static_cast< int >( img_info.strides[2] ) : 1,
		static_cast< int >( img_info.strides[1] ),
		static_cast< int >( img_info.strides[0] ) };

	[[maybe_unused]] std::uint8_t const *img_ptr =
	    static_cast< std::uint8_t const * >( img_info.ptr );

	std::vector< py::ssize_t > out_shape{ height>>1, width>>1 };
	if ( img_info.ndim == 3 )
		out_shape.push_back( channels );

	py::array_t< std::uint8_t > out( out_shape );
	[[maybe_unused]] auto *dst = static_cast< std::uint8_t * >( out.mutable_data() );

	std::size_t const width_2 = out_shape[ 1 ];
	for ( int i = 0; i < height; i+= 2 ) {
		int i_dst = i >> 1;
		for ( int j = 0; j < width; j += 2 ) {
			int j_dst = j >> 1;
			std::size_t const base_src = static_cast<std::size_t>( ( i * width + j ) * channels );
			std::size_t const base_dst = static_cast<std::size_t>( ( i_dst * width_2 + j_dst ) * channels );

			for ( int c = 0; c < channels; ++c ) {
				dst[base_dst + c] = img_ptr[ base_src + c ];
			}
		}
	}

	return out;
}

// Copies the 2x2 output block whose top-left is base_dst from the single
// source pixel at base_src (nearest-neighbour upsampling).
void completeWithNN( std::uint8_t *dst, std::uint8_t const *src,
                     std::size_t base_src, std::size_t base_dst,
                     std::array< int, 3 > const &strides,
                     std::array< int, 3 > const &n_strides, int channels )
{
	for ( int a = 0; a < 2; ++a ) {
		for ( int b = 0; b < 2; ++b ) {
			std::size_t const o = base_dst +
			    static_cast< std::size_t >( a ) * n_strides[2] +
			    static_cast< std::size_t >( b ) * n_strides[1];
			for ( int c = 0; c < channels; ++c ) {
				dst[o + c] = src[base_src + static_cast< std::size_t >( c ) * strides[0]];
			}
		}
	}
}

// Upsamples by 2 in each direction with nearest-neighbour replication.
py::array_t< std::uint8_t > upsample2nn(
    py::array_t< std::uint8_t, py::array::c_style | py::array::forcecast > image )
{
	auto const img_info = image.request();
	if ( img_info.ndim != 2 && img_info.ndim != 3 )
		throw std::runtime_error( "image must be (H, W) or (H, W, C)" );

	int const height   = static_cast< int >( img_info.shape[0] );
	int const width    = static_cast< int >( img_info.shape[1] );
	int const channels = img_info.ndim == 3 ? static_cast< int >( img_info.shape[2] ) : 1;
	if ( height <= 0 || width <= 0 || channels <= 0 )
		throw std::runtime_error( "image must not be empty" );

	// strides[0] = channel, [1] = column, [2] = row (all in bytes).
	std::array< int, 3 > const strides{
		img_info.ndim == 3 ? static_cast< int >( img_info.strides[2] ) : 1,
		static_cast< int >( img_info.strides[1] ),
		static_cast< int >( img_info.strides[0] ) };

	std::uint8_t const *img_ptr = static_cast< std::uint8_t const * >( img_info.ptr );

	std::vector< py::ssize_t > out_shape{ 2 * height, 2 * width };
	if ( img_info.ndim == 3 )
		out_shape.push_back( channels );

	py::array_t< std::uint8_t > out( out_shape );
	auto *dst = static_cast< std::uint8_t * >( out.mutable_data() );

	// out is freshly allocated, hence C-contiguous: one row is 2 * width pixels,
	// not the source's width.
	auto const out_info = out.request();
	// n_strides[0] = channel, [1] = column, [2] = row (all in bytes).
	std::array< int, 3 > const n_strides{
		out_info.ndim == 3 ? static_cast< int >( out_info.strides[2] ) : 1,
		static_cast< int >( out_info.strides[1] ),
		static_cast< int >( out_info.strides[0] ) };

	for ( int i = 0; i < height; ++i ) {
		for ( int j = 0; j < width; ++j ) {
			std::size_t const base_src =
			    static_cast< std::size_t >( ( i * width + j ) * channels );
			std::size_t const base_dst = static_cast< std::size_t >( i << 1 ) * n_strides[2] +
			                             static_cast< std::size_t >( j << 1 ) * n_strides[1];
			completeWithNN( dst, img_ptr, base_src, base_dst, strides, n_strides, channels );
		}
	}

	return out;
}

void completeWithBilinear( std::uint8_t *dst, std::uint8_t const *src,
										 std::size_t base_src, std::size_t base_dst,
										 std::array< int, 3 > const &strides,
										 std::array< int, 3 > const &n_strides, int channels )
{
	std::size_t const corner_00_idx = base_src;
	std::size_t const corner_01_idx = base_src + strides[1];
	std::size_t const corner_10_idx = base_src + strides[2];
	std::size_t const corner_11_idx = base_src + strides[2] + strides[1];
	for ( int a = 0; a < 4; ++a ) {
		float a_param = static_cast<float>( a ) / 3.f;
		for ( int b = 0; b < 4; ++b ) {
			float             b_param = static_cast<float>( b )/3.f;
			std::size_t const o =
			    base_dst +
					static_cast< std::size_t >( a ) * n_strides[2] +
					static_cast< std::size_t >( b ) * n_strides[1];
			for ( int c = 0; c < channels; ++c ) {
				float const res = ( 1.f - a_param ) * ( 1.f - b_param ) * static_cast< float >( src[corner_00_idx + static_cast<std::size_t>( c )] ) +
				            a_param * ( 1.f - b_param ) * static_cast<float>( src[corner_10_idx + static_cast<std::size_t>( c )] ) +
				            ( 1.f - a_param ) * b_param * static_cast< float >( src[corner_01_idx + static_cast<std::size_t>( c )] )+
				            a_param * b_param * static_cast< float >( src[corner_11_idx + static_cast<std::size_t>( c )] );
				dst[o + c] = static_cast< std::uint8_t >( std::round( res ) );
			}
		}
	}
}


// Upsamples by 2 in each direction with nearest-neighbour replication.
py::array_t< std::uint8_t > upsample2bilinear(
    py::array_t< std::uint8_t, py::array::c_style | py::array::forcecast > image )
{
	auto const img_info = image.request();
	if ( img_info.ndim != 2 && img_info.ndim != 3 )
		throw std::runtime_error( "image must be (H, W) or (H, W, C)" );

	int const height   = static_cast< int >( img_info.shape[0] );
	int const width    = static_cast< int >( img_info.shape[1] );
	int const channels = img_info.ndim == 3 ? static_cast< int >( img_info.shape[2] ) : 1;
	if ( height <= 0 || width <= 0 || channels <= 0 )
		throw std::runtime_error( "image must not be empty" );

	// strides[0] = channel, [1] = column, [2] = row (all in bytes).
	std::array< int, 3 > const strides{
		img_info.ndim == 3 ? static_cast< int >( img_info.strides[2] ) : 1,
		static_cast< int >( img_info.strides[1] ),
		static_cast< int >( img_info.strides[0] ) };

	std::uint8_t const *img_ptr = static_cast< std::uint8_t const * >( img_info.ptr );

	std::vector< py::ssize_t > out_shape{ 2 * height, 2 * width };
	if ( img_info.ndim == 3 )
		out_shape.push_back( channels );

	py::array_t< std::uint8_t > out( out_shape );
	auto *dst = static_cast< std::uint8_t * >( out.mutable_data() );

	// out is freshly allocated, hence C-contiguous: one row is 2 * width pixels,
	// not the source's width.
	auto const out_info = out.request();
	// n_strides[0] = channel, [1] = column, [2] = row (all in bytes).
	std::array< int, 3 > const n_strides{
		out_info.ndim == 3 ? static_cast< int >( out_info.strides[2] ) : 1,
		static_cast< int >( out_info.strides[1] ),
		static_cast< int >( out_info.strides[0] ) };

	for ( int i = 0; i + 1< height; ++i ) {
		for ( int j = 0; j + 1 < width; ++j ) {
			std::size_t const base_src =
			    static_cast< std::size_t >( ( i * width + j ) * channels );
			std::size_t const base_dst = static_cast< std::size_t >( i << 1 ) * n_strides[2] +
			                             static_cast< std::size_t >( j << 1 ) * n_strides[1];
			completeWithBilinear( dst, img_ptr, base_src, base_dst, strides, n_strides, channels );
		}
	}

	return out;
}

} // namespace

PYBIND11_MODULE( image_filters, m )
{
	m.doc() = "C++ image filtering used by project_1/main.py";

	// The enum gives readable names on the Python side. The function takes an
	// int, and py::arithmetic() lets enum members convert to it, so both
	// image_filters.Boundary.edge and 1 work.
	py::enum_< BoundaryPolicy >( m, "Boundary", py::arithmetic() )
	    .value( "constant", BoundaryPolicy::Constant )
	    .value( "edge", BoundaryPolicy::Edge )
	    .value( "reflect", BoundaryPolicy::Reflect )
	    .value( "valid", BoundaryPolicy::Valid )
	    .value( "untouched", BoundaryPolicy::Untouched );

	m.def( "convolve_with_filter", &convolve_with_filter, py::arg( "image" ),
	       py::arg( "filter" ),
	       py::arg( "boundary" ) = static_cast< int >( BoundaryPolicy::Edge ),
	       "Correlate an image with a filter (no kernel flip).\n\n"
	       "image:  uint8 array (H, W) or (H, W, C)\n"
	       "filter: float array (kh, kw)\n"
	       "boundary: 0 constant, 1 edge, 2 reflect, 3 valid, 4 untouched\n"
	       "          (Boundary enum members are accepted too)\n"
	       "returns: uint8 array, same shape as image unless boundary=valid" );

	m.def( "downsample", &downsample2, py::arg( "image" ),
		"Downsamples an image by 2, width and height must be even" );

	m.def( "upsample2nn", &upsample2nn, py::arg( "image" ),
	       "Upsamples an image by 2, and uses nearest neighbours interpolation" );
	m.def( "upsample2bilinear", &upsample2bilinear, py::arg( "image" ),
				 "Upsamples an image by 2, and uses bilinear interpolation" );
}
