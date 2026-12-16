package com.adventure.copilot.ui

import android.graphics.BitmapFactory
import android.graphics.Color
import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.recyclerview.widget.RecyclerView
import com.adventure.copilot.databinding.ItemMemoryBinding
import com.adventure.copilot.memory.MemoryEntry
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MemoryAdapter(
    private val onItemClick: (MemoryEntry) -> Unit,
    private val onAcceptClick: (MemoryEntry) -> Unit,
    private val onRejectClick: (MemoryEntry) -> Unit
) : RecyclerView.Adapter<MemoryAdapter.MemoryViewHolder>() {

    private val items = mutableListOf<MemoryEntry>()
    private val timeFmt = SimpleDateFormat("dd/MM HH:mm:ss", Locale.getDefault())

    fun submitList(newItems: List<MemoryEntry>) {
        items.clear()
        items.addAll(newItems)
        notifyDataSetChanged()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): MemoryViewHolder {
        val binding = ItemMemoryBinding.inflate(LayoutInflater.from(parent.context), parent, false)
        return MemoryViewHolder(binding)
    }

    override fun onBindViewHolder(holder: MemoryViewHolder, position: Int) {
        holder.bind(items[position])
    }

    override fun getItemCount(): Int = items.size

    inner class MemoryViewHolder(private val binding: ItemMemoryBinding) :
        RecyclerView.ViewHolder(binding.root) {

        fun bind(item: MemoryEntry) {
            binding.tvEventBadge.text = "[${item.eventType.uppercase(Locale.ROOT)}] • ${item.riskLevel}"
            binding.tvSummary.text = item.summaryVi
            binding.tvMeta.text = "${timeFmt.format(Date(item.timestampMs))} | Sương: ${"%.2f".format(item.fogScore)} | ${item.gpsLabel}"
            binding.tvTags.text = "# ${item.tagsCsv}"

            val file = File(item.imagePath)
            if (file.exists()) {
                val opts = BitmapFactory.Options().apply { inSampleSize = 4 }
                binding.ivThumb.setImageBitmap(BitmapFactory.decodeFile(file.absolutePath, opts))
            } else {
                binding.ivThumb.setImageDrawable(null)
            }

            val accLabel = when (item.acceptanceStatus) {
                "ACCEPTED" -> "ĐÃ NGHIỆM THU"
                "REJECTED" -> "BÁO GIẢ (LOẠI)"
                else -> "CHỜ DUYỆT"
            }
            val syncLabel = when (item.syncStatus) {
                "SYNCED" -> "Đã đẩy Server (#${item.serverId})"
                "FAILED" -> "Lỗi đồng bộ"
                else -> "Lưu cục bộ"
            }
            binding.tvSyncBadge.text = "$accLabel • $syncLabel"
            binding.tvSyncBadge.setTextColor(
                when (item.acceptanceStatus) {
                    "ACCEPTED" -> Color.rgb(129, 199, 132)
                    "REJECTED" -> Color.rgb(239, 154, 154)
                    else -> Color.rgb(255, 213, 79)
                }
            )

            binding.root.setOnClickListener { onItemClick(item) }
            binding.btnAcceptMemory.setOnClickListener { onAcceptClick(item) }
            binding.btnRejectMemory.setOnClickListener { onRejectClick(item) }
        }
    }
}
