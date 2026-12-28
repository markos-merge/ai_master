class_name RectangleEnvCollisionResolver
extends EnvCollisionResolver

var bb_min: Vector3 = Vector3( -300, -300, -300 )
var bb_max: Vector3 = Vector3(  300,  300,  300 )
var bb_mid: Vector3 = ( bb_min + bb_max ) * 0.5

var n: PackedVector3Array = PackedVector3Array([
	Vector3(  1,  0,  0 ),
	Vector3( -1,  0,  0 ),
	Vector3(  0,  1,  0 ),
	Vector3(  0, -1,  0 ),
	Vector3(  0,  0,  1 ),
	Vector3(  0,  0, -1 ),
	])

var p: PackedVector3Array = PackedVector3Array([
	Vector3( bb_min.x, bb_mid.y, bb_mid.z ),
	Vector3( bb_max.x, bb_mid.y, bb_mid.z ),
	Vector3( bb_mid.x, bb_min.y, bb_mid.z ),
	Vector3( bb_mid.x, bb_max.y, bb_mid.z ),
	Vector3( bb_mid.x, bb_mid.y, bb_min.z ),
	Vector3( bb_mid.x, bb_mid.y, bb_max.z ),
	])


func pntToLineMinPar( b1: Vector3, dir: Vector3, pos: Vector3 )->float:
	return ( pos - b1 ).dot(dir)/dir.length_squared()

func pntToLineSegmentDistSq( b1: Vector3, dir: Vector3, pos: Vector3 )->float:
	var t: float = pntToLineMinPar( b1, dir, pos )
	t = min( max( 0, t ), 1 )

	return ( b1 + t*dir - pos ).length_squared()

func distFromPlane( p: Vector3, n: Vector3, pos: Vector3 )->float:
	return abs( n.dot( pos - p ) )

func _findIfCollide( old_pos: Vector3, radius, new_pos: Vector3, i: int )->bool:
	return distFromPlane( p[i], n[i], new_pos ) <= radius or n[i].dot( new_pos - p[i] ) < 0


class CollisionWithWallDescriptor:
	var line: int = -1
	var pnt: Vector3 = Vector3.ZERO
	var t: float = 0.0
	var normal: Vector3 = Vector3.ZERO

func _findCollisionWithBoundary( old_pos: Vector3, radius: float, new_pos: Vector3, i: int ) -> CollisionWithWallDescriptor:
	var normal: Vector3 = n[i]
	var motion: Vector3 = new_pos - old_pos

	var d0: float = ( old_pos - p[i] ).dot( normal )
	var vn: float = motion.dot( normal )

	if absf( vn ) <= 0.000001:
		return _make_wall_desc( i, old_pos, new_pos, 0.0 ) if absf( d0 ) <= radius else null

	var t_entry: float = ( radius - d0 ) / vn
	var t_exit: float = ( -radius - d0 ) / vn
	var t: float = minf( t_entry, t_exit )

	if t < 0.0 or t > 1.0:
		return _make_wall_desc( i, old_pos, new_pos, 0.0 ) if absf( d0 ) <= radius else null

	return _make_wall_desc( i, old_pos, new_pos, t )

func _make_wall_desc( i: int, old_pos: Vector3, new_pos: Vector3, t: float ) -> CollisionWithWallDescriptor:
	t = clampf( t, 0.0, 1.0 )

	var desc := CollisionWithWallDescriptor.new()
	desc.line = i
	desc.t = t
	desc.pnt = old_pos.lerp( new_pos, t )
	desc.normal = n[i]
	return desc

func _collideWithWall( old_pos: Vector3, radius: float, new_pos: Vector3 ) -> CollisionWithWallDescriptor:
	var best: CollisionWithWallDescriptor = null
	for i in n.size():
		if _findIfCollide( old_pos, radius, new_pos, i ):
			var c := _findCollisionWithBoundary( old_pos, radius, new_pos, i )
			if c != null and ( best == null or c.t < best.t ):
				best = c
	return best

func collide( obj: Object, dt: float )->Vector3:
	if not obj.has_method( "get_velocity" ):
		return Vector3.ZERO
	var old_pos: Vector3 = obj.get( "global_position" )
	var radius: float = obj.call( "get_radius" ) if obj.has_method( "get_radius" ) else 0.0
	var rem_delta: float = dt
	var cur_vel: Vector3 = obj.call( "get_velocity" )
	var new_pos: Vector3 = old_pos + cur_vel*rem_delta

	var wall_collision: CollisionWithWallDescriptor = _collideWithWall( old_pos, radius, new_pos )
	var bounces: int = 0
	while wall_collision != null && rem_delta > 0 && bounces < 8:
		bounces += 1
		var speed_sq: float = cur_vel.length_squared()
		if speed_sq < 0.000001:
			break
		var travel: float = cur_vel.dot( wall_collision.pnt - old_pos )/speed_sq
		if travel <= 0.0:
			var line: Vector3 = p[wall_collision.line]
			var depth: float = clampf( radius - wall_collision.normal.dot( old_pos - line ), 0.0, radius )
			old_pos += wall_collision.normal*( depth + 0.001 )
			new_pos = old_pos + cur_vel*rem_delta
			wall_collision = _collideWithWall( old_pos, radius, new_pos )
			continue

		rem_delta = max( 0, rem_delta - travel )
		var normal: Vector3 = wall_collision.normal
		var v_n: Vector3 = cur_vel.dot( normal ) * normal
		var v_v: Vector3 = cur_vel - v_n
		cur_vel = -v_n*World.collision_wall_epsilon + v_v
		old_pos = wall_collision.pnt
		new_pos = old_pos + cur_vel*rem_delta
		wall_collision= _collideWithWall( old_pos, radius, new_pos )
	
	obj.set( "global_position", old_pos + cur_vel*rem_delta )
	obj.set( "velocity", cur_vel )
	return cur_vel
	

