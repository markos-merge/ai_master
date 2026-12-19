extends Node2D
var dragging: bool = false
func _input(event):
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT and event.ctrl_pressed:
		self.global_position = event.position
		dragging = true
		if dragging and not event.pressed:
			dragging = false

	if event is InputEventMouseMotion and dragging:
		# While dragging, move the sprite with the mouse.
		self.position = get_global_mouse_position()
