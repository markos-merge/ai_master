class_name SphereEnvCollisionResolver
extends EnvCollisionResolver

var center: Vector3 = Vector3.ZERO
var radius: float = 300.0
var friction: float = 0.5

func collide( obj: Object, dt: float )->Vector3:
	if not obj.has_method( "get_radius" ):
		return Vector3.ZERO

	var pos: Vector3 = obj.get( "global_position" )
	var vel: Vector3 = obj.get( "velocity" )
	var particle_radius: float = obj.call( "get_radius" )
	var boundary: float = maxf( radius - particle_radius, 0.0 )

	var new_pos: Vector3 = pos + vel*dt
	var rel: Vector3 = new_pos - center
	var dist: float = rel.length()

	if dist > boundary:
		var outward: Vector3 = rel / dist
		new_pos = center + outward * boundary
		var v_n: float = vel.dot( outward )
		if v_n > 0.0:
			var v_v: Vector3 = vel - outward * v_n
			v_v *= clampf( friction, 0.0, 1.0 )
			vel = -outward * v_n * World.collision_wall_epsilon + v_v

	obj.set( "global_position", new_pos )
	obj.set( "velocity", vel )
	return vel
