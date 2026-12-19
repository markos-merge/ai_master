@tool
extends Node2D
## Draws this node's local 2D frame: +X (red, right) and +Y (green, down).
##
## Sizes are specified in screen pixels and counter-scaled, so an ancestor's
## scale (e.g. triangle_object's 30x) does not turn the axes into giant bars.
## Put this as a child of the MeshInstance2D so it inherits the triangle's
## position and rotation and is drawn after (on top of) the mesh.

@export var length: float = 60.0:
	set(value):
		length = value
		queue_redraw()

@export var width: float = 2.0:
	set(value):
		width = value
		queue_redraw()

@export var x_color: Color = Color.RED:
	set(value):
		x_color = value
		queue_redraw()

@export var y_color: Color = Color.GREEN:
	set(value):
		y_color = value
		queue_redraw()

@export var draw_labels: bool = true:
	set(value):
		draw_labels = value
		queue_redraw()

@export var font_size: int = 14:
	set(value):
		font_size = value
		queue_redraw()


func _draw() -> void:
	# Cancel inherited scale so length/width/font keep their pixel size.
	var s := global_scale
	if is_zero_approx(s.x) or is_zero_approx(s.y):
		return
	draw_set_transform(Vector2.ZERO, 0.0, Vector2(1.0 / s.x, 1.0 / s.y))

	var x_end := Vector2(length, 0.0)
	var y_end := Vector2(0.0, length)

	draw_line(Vector2.ZERO, x_end, x_color, width, true)
	draw_line(Vector2.ZERO, y_end, y_color, width, true)

	draw_colored_polygon(
		PackedVector2Array([x_end, x_end + Vector2(-10, -5), x_end + Vector2(-10, 5)]),
		x_color
	)
	draw_colored_polygon(
		PackedVector2Array([y_end, y_end + Vector2(-5, -10), y_end + Vector2(5, -10)]),
		y_color
	)

	# if draw_labels:
	# 	var font := ThemeDB.fallback_font
	# 	draw_string(font, x_end + Vector2(6, 5), "x",
	# 			HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, x_color)
	# 	draw_string(font, y_end + Vector2(6, 5), "y",
	# 			HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, y_color)
