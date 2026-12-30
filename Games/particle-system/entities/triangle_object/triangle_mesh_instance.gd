extends Node2D

func _make_triangle(arr_mesh):
	var arrays = []
	arrays.resize(Mesh.ARRAY_MAX)

	var verts = PackedVector2Array([
		Vector2.from_angle(0),
		Vector2.from_angle(3*PI/4.),
		Vector2.from_angle(5*PI/4.),
	])
	arrays[Mesh.ARRAY_VERTEX] = verts
	#arrays[Mesh.ARRAY_TEX_UV] = uvs

	arr_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	
func _ready():
	var mesh_instance = MeshInstance2D.new()
	var arr_mesh = ArrayMesh.new()

	#arrays[Mesh.ARRAY_TEX_UV] = uvs
	_make_triangle(arr_mesh)

	mesh_instance.mesh = arr_mesh
	add_child(mesh_instance)
