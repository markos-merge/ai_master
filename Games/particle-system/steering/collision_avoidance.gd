extends Node
## Collision avoidance (3D): steer around every object in the agent's
## `close_objects` dictionary (filled by the Area3D sensors) plus any static
## body / wall found by a lookahead ray along the agent's travel direction.

@export var _lookahead: float = 2.5
@export var _ray_height: float = 0.9
@export var _max_accel: float = 20.0


func apply_force(obj) -> Vector3:
	if not is_instance_valid(obj) or not (obj is CharacterBody3D):
		return Vector3.ZERO
	var agent := obj as CharacterBody3D
	var travel_dir := Vector3(agent.velocity.x, 0.0, agent.velocity.z)
	if travel_dir.length_squared() < 0.0001 and agent.has_method("get_steering_direction"):
		travel_dir = agent.call("get_steering_direction")
	if travel_dir.length_squared() < 0.0001:
		return Vector3.ZERO

	var direction := compute_direction(agent, travel_dir.normalized())
	var force := direction * _max_accel
	if agent.has_method("get_mass"):
		force *= agent.get_mass()
	return force


func compute_direction(agent: CharacterBody3D, travel_dir: Vector3) -> Vector3:
	if travel_dir.length_squared() < 0.0001:
		return Vector3.ZERO
	travel_dir = travel_dir.normalized()
	var avoidance := Vector3.ZERO

	var close_objects: Dictionary = agent.get("close_objects") if "close_objects" in agent else {}
	for obstacle in close_objects:
		if not (obstacle is Node3D):
			continue
		var normal := _obstacle_normal(agent, obstacle)
		if normal.length_squared() > 0.0001:
			var tangent := Vector3.UP.cross(normal)
			if tangent.length_squared() < 0.0001:
				tangent = Vector3.RIGHT
			if tangent.dot(travel_dir) < 0.0:
				tangent = -tangent
			avoidance += normal * 0.5 + tangent

	var hit := _raycast_ahead(agent, travel_dir)
	if not hit.is_empty():
		var hit_normal: Vector3 = hit.get("normal", Vector3.ZERO)
		hit_normal.y = 0.0
		if hit_normal.length_squared() > 0.0001:
			hit_normal = hit_normal.normalized()
			var slide: Vector3 = travel_dir - hit_normal * travel_dir.dot(hit_normal)
			if slide.length_squared() < 0.0001:
				slide = Vector3.UP.cross(hit_normal)
			avoidance += slide.normalized() + hit_normal * 0.5

	if avoidance.length_squared() < 0.0001:
		return Vector3.ZERO
	return avoidance.normalized()


func _obstacle_normal(agent: CharacterBody3D, obstacle: Node3D) -> Vector3:
	var half := Vector3.ZERO
	var mesh_node := obstacle.get_node_or_null("Mesh") as MeshInstance3D
	if mesh_node == null and obstacle is MeshInstance3D:
		mesh_node = obstacle as MeshInstance3D
	var center: Vector3 = obstacle.global_position
	if mesh_node != null and mesh_node.mesh is BoxMesh:
		half = (mesh_node.mesh as BoxMesh).size * 0.5
		center = mesh_node.global_position
	var rel: Vector3 = agent.global_position - center
	rel.y = 0.0
	if half.length_squared() < 0.0001:
		return rel.normalized() if rel.length_squared() > 0.0001 else Vector3.ZERO
	var closest := Vector3(clampf(rel.x, -half.x, half.x), 0.0, clampf(rel.z, -half.z, half.z))
	var away: Vector3 = rel - closest
	if away.length_squared() < 0.0001:
		away = rel
	if away.length_squared() < 0.0001:
		return Vector3.ZERO
	return away.normalized()


func _raycast_ahead(agent: CharacterBody3D, travel_dir: Vector3) -> Dictionary:
	var origin: Vector3 = agent.global_position + Vector3(0.0, _ray_height, 0.0)
	var query := PhysicsRayQueryParameters3D.create(origin, origin + travel_dir * _lookahead, 1, [agent.get_rid()])
	query.collide_with_areas = false
	query.collide_with_bodies = true
	return agent.get_world_3d().direct_space_state.intersect_ray(query)
