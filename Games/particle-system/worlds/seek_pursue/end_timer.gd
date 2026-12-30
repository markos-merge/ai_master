extends Timer
## Ends the current steering scene when the demo time is up.

func _ready() -> void:
	var callback := Callable(self, "_on_timer_timeout")
	if not timeout.is_connected(callback):
		timeout.connect(callback)

func _on_timer_timeout() -> void:
	var scene := get_parent()
	if not is_instance_valid(scene):
		return

	var main := scene.get_parent()
	if is_instance_valid(main) and "cur_world" in main and main.cur_world == scene:
		main.cur_world = null
	else:
		# Running the scene on its own (no Main.cur_world to clear).
		scene.queue_free()
