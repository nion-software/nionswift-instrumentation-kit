# system imports
import gettext
import operator
import typing

# local libraries
from nion.instrumentation import HardwareSource
from nion.ui import UserInterface
from nion.utils import Binding
from nion.utils import Event
from nion.utils import Model
from nion.utils import Stream
from nion.utils.ReferenceCounting import weak_partial


_ = gettext.gettext


class PersistentStorageInterface(typing.Protocol):
    def get_persistent_string(self, key: str, default_value: typing.Optional[str] = None) -> str: ...
    def set_persistent_string(self, key: str, value: str) -> None: ...


class HardwareSourceChoice:
    def __init__(self, choice_model: Model.PropertyModel[str],
                 filter: typing.Optional[typing.Callable[[HardwareSource.HardwareSource], bool]] = None,
                 *, allow_none: bool = False, follows_choice_model: bool = False) -> None:
        self.__choice_model = choice_model
        self.__allow_none = allow_none
        self.__is_selecting_from_choice_model = False
        self.hardware_sources_model = Model.PropertyModel[typing.List[typing.Optional[HardwareSource.HardwareSource]]](list())
        self.hardware_source_index_model = Model.PropertyModel[int](0)
        self.hardware_source_changed_event = Event.Event()
        self.__filter = filter or (lambda x: True)
        self.__hardware_source_added_event_listener = HardwareSource.HardwareSourceManager().hardware_source_added_event.listen(weak_partial(HardwareSourceChoice.__rebuild_hardware_source_list, self))
        self.__hardware_source_removed_event_listener = HardwareSource.HardwareSourceManager().hardware_source_removed_event.listen(weak_partial(HardwareSourceChoice.__rebuild_hardware_source_list, self))
        self.__rebuild_hardware_source_list(self.hardware_source)

        hardware_source_id = choice_model.value
        new_index = None
        hardware_sources = self.hardware_sources_model.value or list()
        for index, hardware_source in enumerate(hardware_sources):
            if hardware_source and hardware_source.hardware_source_id == hardware_source_id:
                new_index = index
                break
        new_index = new_index if new_index is not None else 0 if len(hardware_sources) > 0 else None
        self.hardware_source_index_model.value = new_index
        self.hardware_source_changed_event.fire(self.hardware_source)

        self.__property_changed_event_listener = self.hardware_source_index_model.property_changed_event.listen(weak_partial(HardwareSourceChoice.__update_current_hardware_source, self))

        # a choice which follows its choice model selects the hardware source which corresponds to each change of the
        # model's id, such as a restore of a configuration.
        self.__choice_model_changed_event_listener: Event.EventListener | None = None
        if follows_choice_model:
            self.__choice_model_changed_event_listener = choice_model.property_changed_event.listen(weak_partial(HardwareSourceChoice.__handle_choice_model_changed, self))

    @property
    def hardware_source_count(self) -> int:
        hardware_sources = self.hardware_sources_model.value or list()
        return len(hardware_sources)

    @property
    def hardware_sources(self) -> typing.Sequence[typing.Optional[HardwareSource.HardwareSource]]:
        return self.hardware_sources_model.value or list()

    @property
    def hardware_source(self) -> typing.Optional[HardwareSource.HardwareSource]:
        index = self.hardware_source_index_model.value or 0
        hardware_sources = self.hardware_sources_model.value or list()
        return hardware_sources[index] if 0 <= index < len(hardware_sources) else None

    def create_combo_box(self, ui: UserInterface.UserInterface) -> UserInterface.ComboBoxWidget:
        def item_getter(item: typing.Optional[HardwareSource.HardwareSource]) -> str:
            return item.display_name if item else _("None")

        combo_box = ui.create_combo_box_widget(self.hardware_sources_model.value, item_getter=item_getter)
        combo_box.bind_items(Binding.PropertyBinding(self.hardware_sources_model, "value"))
        combo_box.bind_current_index(Binding.PropertyBinding(self.hardware_source_index_model, "value"))
        return combo_box

    def __rebuild_hardware_source_list(self, h: typing.Optional[HardwareSource.HardwareSource]) -> None:
        # keep selected item the same
        old_index = self.hardware_source_index_model.value or 0
        hardware_sources = self.hardware_sources_model.value or list()
        old_hardware_source = hardware_sources[old_index] if 0 <= old_index < len(hardware_sources) else None
        items: typing.List[typing.Optional[HardwareSource.HardwareSource]] = list()
        for hardware_source in HardwareSource.HardwareSourceManager().hardware_sources:
            if self.__filter(hardware_source):
                items.append(hardware_source)
        items = sorted(items, key=operator.attrgetter("display_name"))
        if self.__allow_none:
            items.insert(0, None)
        self.hardware_sources_model.value = items
        new_index = None
        for index, maybe_hardware_source in enumerate(self.hardware_sources_model.value):
            if maybe_hardware_source == old_hardware_source:
                new_index = index
                break
        new_index = new_index if new_index is not None else 0 if len(self.hardware_sources_model.value) > 0 else None
        self.hardware_source_index_model.value = new_index
        self.hardware_source_changed_event.fire(self.hardware_source)

    def __update_current_hardware_source(self, key: str) -> None:
        if key == "value":
            hardware_source = self.hardware_source
            # keep the saved choice while there are no hardware sources, and while the choice model selects the hardware source.
            if self.hardware_sources and not self.__is_selecting_from_choice_model:
                self.__choice_model.value = hardware_source.hardware_source_id if hardware_source else None
            self.hardware_source_changed_event.fire(hardware_source)

    def __handle_choice_model_changed(self, key: str) -> None:
        if key == "value":
            hardware_source_id = self.__choice_model.value
            hardware_sources = self.hardware_sources
            current_hardware_source = self.hardware_source
            if not hardware_sources or (current_hardware_source and current_hardware_source.hardware_source_id == hardware_source_id):
                return
            # as when the choice is made, an id which doesn't correspond to a registered hardware source selects the first
            # one, and the choice model keeps the id.
            new_index = next((index for index, hardware_source in enumerate(hardware_sources) if hardware_source and hardware_source.hardware_source_id == hardware_source_id), 0)
            self.__is_selecting_from_choice_model = True
            try:
                self.hardware_source_index_model.value = new_index
            finally:
                self.__is_selecting_from_choice_model = False


class HardwareSourceChoiceStream(Stream.AbstractStream[HardwareSource.HardwareSource]):

    def __init__(self, hardware_source_choice: HardwareSourceChoice):
        super().__init__()
        # outgoing messages
        self.value_stream = Event.Event()
        # initialize
        self.__value: typing.Optional[HardwareSource.HardwareSource] = None
        # listen for display changes
        self.__hardware_source_changed_listener = hardware_source_choice.hardware_source_changed_event.listen(self.__hardware_source_changed)
        self.__hardware_source_changed(hardware_source_choice.hardware_source)

    def about_to_delete(self) -> None:
        self.__hardware_source_changed_listener.close()
        self.__hardware_source_changed_listener = typing.cast(typing.Any, None)
        super().about_to_delete()

    @property
    def value(self) -> typing.Optional[HardwareSource.HardwareSource]:
        return self.__value

    def __hardware_source_changed(self, hardware_source: typing.Optional[HardwareSource.HardwareSource]) -> None:
        if hardware_source != self.__value:
            self.__value = hardware_source
            self.value_stream.fire(self.__value)
