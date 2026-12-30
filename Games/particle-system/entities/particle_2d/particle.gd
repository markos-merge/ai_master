class_name Particle
extends CharacterBody2D

var is_player = false
var mass: float = 1
@onready var forces: Node = $Forces
var external_force: Vector2 = Vector2.ZERO
var bb_min: Vector2 = Vector2( 100, 100 )
var bb_max: Vector2 = Vector2( 700, 700 )
var n: PackedVector2Array = PackedVector2Array([Vector2( 0, 1 ), Vector2( -1, 0 ), Vector2( 0, -1 ), Vector2( 1, 0 ) ] )
var p: PackedVector2Array = PackedVector2Array([Vector2( 100, 100 ), Vector2( 700, 100 ), Vector2( 700, 700 ), Vector2( 100, 700 )])
var d: PackedVector2Array = PackedVector2Array([p[1] - p[0], p[2] - p[1], p[3] - p[2], p[0] - p[3] ])

@onready var collision_shape: CollisionShape2D = $CollisionShape2D
@onready var radius: float = 1.*self.scale.x

func _ready() -> void:
	add_to_group( "particles" )

func get_radius() -> float:
	if collision_shape != null and collision_shape.shape is CircleShape2D:
		return (collision_shape.shape as CircleShape2D).radius * scale.x
	return radius

func get_radius_sq() -> float:
	var r := get_radius()
	return r * r

func set_mass( m: float ):
	mass = m

func get_mass():
	return mass
 
func isPlayer():
	return is_player

func setIsPlayer( player: bool ):
	is_player = player

func add_force(force: Vector2) -> void:
	external_force += force

func pntToLineMinPar( b1, dir, pos )->float:
	return ( pos - b1 ).dot(dir)/dir.length_squared()

func pntToLineSegmentDistSq( b1, dir, pos )->float:
	var t: float = pntToLineMinPar( b1, dir, pos )
	t = min( max( 0, t ), 1 )
	
	return ( b1 + t*dir - pos ).length_squared()
	
func _cross2( f: Vector2, g: Vector2 ) -> float:
	return f.x * g.y - f.y * g.x

func _findIfCollide( old_pos: Vector2, new_pos: Vector2, i: int )->bool:
	return pntToLineSegmentDistSq( p[i], d[i], new_pos ) <= get_radius_sq() or n[i].dot( new_pos - p[i] ) < 0
	
class CollisionWithWallDescriptor:
	var line: int = -1
	var pnt: Vector2 = Vector2.ZERO
	var t: float = 0.0
	var normal: Vector2 = Vector2.ZERO

func _findCollisionWithBoundary( old_pos: Vector2, new_pos: Vector2, i: int ) -> CollisionWithWallDescriptor:
	var di: Vector2 = d[i]
	var di_len_sq: float = di.length_squared()
	if di_len_sq == 0.0:
		return null

	var K: float = _cross2( old_pos - p[i], di )
	var M: float = _cross2( new_pos - old_pos, di )
	var a: float = M * M
	var b: float = 2.0 * K * M
	var c: float = K * K - get_radius_sq() * di_len_sq

	if a == 0.0:
		return _make_wall_desc( i, old_pos, new_pos, 0.0 ) if c <= 0.0 else null

	var disc: float = b * b - 4.0 * a * c
	if disc < 0.0:
		return null

	var sq: float = sqrt( disc )
	var t: float = (-b - sq) / (2.0 * a)
	if t < 0.0:
		return _make_wall_desc( i, old_pos, new_pos, 0.0 ) if c <= 0.0 else null
	return _make_wall_desc( i, old_pos, new_pos, t )

func _make_wall_desc( i: int, old_pos: Vector2, new_pos: Vector2, t: float ) -> CollisionWithWallDescriptor:
	t = clampf( t, 0.0, 1.0 )
	var di: Vector2 = d[i]
	var center: Vector2 = old_pos.lerp( new_pos, t )
	if _cross2( center - p[i], di ) > 0.0:
		return null
	if pntToLineSegmentDistSq( p[i], di, center ) > get_radius_sq() + 0.01:
		return null

	var desc := CollisionWithWallDescriptor.new()
	desc.line = i
	desc.t = t
	desc.pnt = center
	desc.normal = n[i]
	return desc

func _collideWithWall( old_pos: Vector2, new_pos: Vector2 ) -> CollisionWithWallDescriptor:
	var best: CollisionWithWallDescriptor = null
	for i in 4:
		if _findIfCollide( old_pos, new_pos, i ):
			var c := _findCollisionWithBoundary( old_pos, new_pos, i )
			if c != null and ( best == null or c.t < best.t ):
				best = c
	return best

func _net_force() -> Vector2:
	var total := external_force
	external_force = Vector2.ZERO

	if not is_instance_valid(forces):
		return total
	for f in forces.get_children():
		if f.has_method("apply_force"):
			total += f.apply_force(self)
	return total

func _physics_process(delta: float) -> void:
	if isPlayer():
		if Input.is_action_pressed("move_left") or Input.is_action_pressed("move_right") or Input.is_action_pressed("move_up") or Input.is_action_pressed("move_down"):
			var direction = Input.get_vector("move_left", "move_right", "move_up", "move_down")
			add_force( direction*8000 )
	else:
		pass


	var old_pos: Vector2 = self.global_position
	var coll_info = move_and_collide(velocity * delta)
	if coll_info:
		var collider = coll_info.get_collider()
		if collider is Particle:
			var other: Particle = collider
			var m1 = get_mass()
			var m2 = other.get_mass()
			var x1 = global_position
			var x2 = other.global_position
			var v1 = velocity
			var v2 = other.velocity
			
			var d: Vector2 = x1 - x2
			var rel: float = ( v1 - v2 ).dot( d )
			var k: float = 2.0 * rel / d.length_squared()
			velocity = v1 - k * ( m2 / ( m1 + m2 ) ) * d
			other.velocity = v2 + k * ( m1 / ( m1 + m2 ) ) * d
			global_position = old_pos
		else:
			var normal = coll_info.get_normal()
			var v_n: Vector2 = velocity.dot( normal ) * normal
			var v_v: Vector2 = velocity - v_n
			velocity = -v_n*World.collision_wall_epsilon + v_v
			
	var rem_delta: float = delta
	var cur_vel: Vector2 = velocity
	var new_pos: Vector2 = old_pos + cur_vel*rem_delta
	
	var wall_collision: CollisionWithWallDescriptor = _collideWithWall( old_pos, new_pos )
	var bounces: int = 0
	while wall_collision != null && rem_delta > 0 && bounces < 8:
		bounces += 1
		var speed_sq: float = cur_vel.length_squared()
		if speed_sq < 0.000001:
			break
		#if for some reason we are at the wall already
		var travel: float = cur_vel.dot( wall_collision.pnt - old_pos )/speed_sq
		if travel <= 0.0:
			var line: Vector2 = p[wall_collision.line]
			var depth: float = clampf( get_radius() - wall_collision.normal.dot( old_pos - line ), 0.0, get_radius() )
			old_pos += wall_collision.normal*( depth + 0.001 )
			new_pos = old_pos + cur_vel*rem_delta
			wall_collision = _collideWithWall( old_pos, new_pos )
			continue

		rem_delta = max( 0, rem_delta - travel )
		var normal: Vector2 = wall_collision.normal
		var v_n: Vector2 = cur_vel.dot( normal ) * normal
		var v_v: Vector2 = cur_vel - v_n
		cur_vel = -v_n*World.collision_wall_epsilon + v_v
		old_pos = wall_collision.pnt 
		new_pos = old_pos + cur_vel*rem_delta
		wall_collision= _collideWithWall( old_pos, new_pos )

	self.global_position = old_pos + cur_vel*rem_delta
	self.velocity = cur_vel + _net_force()/get_mass()*delta
